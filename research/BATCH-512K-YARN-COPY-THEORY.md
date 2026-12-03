# RX 6800: 524288-capacity YaRN + copy, 4–8 concurrent BGEN

**Stage 2 target lock.** The Stage-1 workload was 4096/16384 prompt tokens per slot at a **configured** 524288-token context, not a 524288-token prompt. Stage 1 has 49 completed runs and six active-copy GPU captures; there is no nocopy GPU capture, no live per-step expert inventory, and no per-layer parity capture. All hardware and wave budgets below are **[INFERENCE]** unless marked observed. No runs were repeated on the card for this audit.

## Stage-1 baseline — observed

Source: `/tmp/polystrata_512k_yarn_copy_baseline/{summary.json,baseline.md,*/kernel-ledger.md}`; report tables below and all six phase ledgers in the appendix are verbatim. Archive SHA-256: `summary.json` `e099b3bebb850395647133b36f102faddd2c68cb474f18cd0684866f47bdf8a7`; `baseline.md` `edd4804d47edc87ad0893993c97b8d0d5c7d9f17e9c97ea2801606b00004e7f3`. Audited executable SHA-256 `dfd7b34c7a3b54778574841b45114053375b18b77ac17db7b46391193e3b6b07`. Same target model/engine flags across arms (`--kv q8_0 --max-context 524288 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0 --lookup 3`); only layout/modules, C, and the named admission mode vary. `all4` is SAW4 + BFLA + Hachi enabled + Leap + resident-trim, with YaRN and copy unless labeled nocopy. Both comparison arms also use YaRN and copy. A `revised` replaces only zero-based slot 2; `queued` offers eight requests with B=4 and refills on BDONE. For B `preload`, the separate prefix preparation is excluded from reported E2E but is included in the profiler's prefill phase; it is not cold performance. All rates count generated tokens, not input tokens. Load expert count is not a decode-time residency measurement. Peak VRAM is sampled.

| run | status | experts | ready MiB | peak MiB | admission s | post-admission tok/s | e2e tok/s | full-C tok/s | early finishes | concurrent accept/offer/rewind |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| A-all4-c4-baseline | completed | 10240 | 15484.71 | 15637.16 | 8.42 | 166.13 | 88.84 | 168.97 | {'2': {'generated': 68, 'finish': 'stop'}} | 765/817/33 |
| A-all4-c4-profile | completed | 10240 | 15484.70 | 15637.16 | 8.97 | 146.77 | 80.71 | 153.79 | {'2': {'generated': 68, 'finish': 'stop'}} | 765/817/33 |
| A-all4-c4-queued | completed | 10240 | 15484.70 | 15637.17 | 25.63 | 183.88 | 98.40 | - | {'2': {'generated': 68, 'finish': 'stop'}, '4': {'generated': 122, 'finish': 'stop'}} | 1539/1677/91 |
| A-all4-c4-revised | completed | 10240 | 15484.69 | 15637.15 | 8.47 | 187.62 | 105.76 | 217.37 | {} | 1058/1123/39 |
| A-all4-c4-revisedprofile | completed | 10240 | 15484.71 | 15637.17 | 8.87 | 167.64 | 97.23 | 197.70 | {} | 1058/1123/39 |
| A-all4-c4-revisedqueued | completed | 10240 | 15484.70 | 15639.32 | 27.99 | 188.86 | 105.43 | - | {'4': {'generated': 122, 'finish': 'stop'}} | 1863/2016/97 |
| A-all4-c6-baseline | completed | 10240 | 15657.36 | 15859.10 | 12.44 | 186.62 | 99.21 | 168.85 | {'2': {'generated': 68, 'finish': 'stop'}} | 1366/1447/54 |
| A-all4-c6-revised | completed | 10240 | 15657.36 | 15859.12 | 12.35 | 196.52 | 109.90 | 216.56 | {} | 1659/1753/60 |
| A-all4-c8-baseline | completed | 10240 | 15830.02 | 15918.68 | 20.12 | 145.20 | 81.18 | 90.81 | {'2': {'generated': 111, 'finish': 'stop'}} | 1786/1982/143 |
| A-all4-c8-nocopy | completed | 10240 | 15469.99 | 15718.93 | 16.56 | 233.06 | 117.13 | 236.92 | {'4': {'generated': 307, 'finish': 'stop'}} | 0/0/0 |
| A-all4-c8-profile | completed | 10240 | 15830.02 | 15918.68 | 21.25 | 127.99 | 73.81 | 82.83 | {'2': {'generated': 111, 'finish': 'stop'}} | 1786/1982/143 |
| A-all4-c8-revised | completed | 10240 | 15830.01 | 15918.67 | 20.43 | 150.84 | 86.18 | 157.22 | {} | 1875/2086/158 |
| A-all4-c8-revisednocopy | completed | 10240 | 15470.00 | 15718.95 | 16.43 | 234.13 | 117.87 | 237.82 | {'4': {'generated': 307, 'finish': 'stop'}} | 0/0/0 |
| A-all4-c8-revisedprofile | completed | 10240 | 15830.02 | 15918.68 | 21.03 | 130.01 | 78.06 | 136.33 | {} | 1875/2086/158 |
| A-q8-c4-baseline | completed | 10240 | 15824.15 | 15896.11 | 12.15 | 113.42 | 67.87 | 120.58 | {} | 981/1072/65 |
| A-q8-c4-revised | completed | 10240 | 15824.15 | 15896.25 | 13.01 | 107.88 | 64.08 | 109.44 | {} | 726/845/77 |
| A-q8-c6-baseline | completed | 10047 | 15878.98 | 15895.62 | 17.18 | 118.75 | 71.44 | 124.00 | {} | 1206/1360/101 |
| A-q8-c6-revised | completed | 10047 | 15878.99 | 15895.63 | 17.73 | 122.63 | 71.89 | 128.45 | {} | 1307/1411/76 |
| A-q8-c8-baseline | completed | 9805 | 15878.48 | 15878.48 | 22.31 | 136.49 | 78.08 | 144.65 | {'4': {'generated': 475, 'finish': 'stop'}} | 2319/2522/141 |
| A-q8-c8-revised | completed | 9805 | 15878.48 | 15878.48 | 23.15 | 107.66 | 67.01 | 107.98 | {} | 1577/1805/150 |
| A-turbo-c4-baseline | completed | 10240 | 15793.23 | 15887.52 | 11.92 | 108.72 | 66.66 | 110.54 | {} | 1164/1237/54 |
| A-turbo-c4-revised | completed | 10240 | 15793.23 | 15887.52 | 15.22 | 106.90 | 59.64 | 107.26 | {} | 1155/1255/72 |
| A-turbo-c6-baseline | completed | 10084 | 15879.00 | 15897.72 | 16.36 | 109.72 | 69.34 | 115.89 | {} | 1507/1634/100 |
| A-turbo-c6-revised | completed | 10084 | 15879.00 | 15897.73 | 16.81 | 109.56 | 66.97 | 110.34 | {'3': {'generated': 327, 'finish': 'stop'}} | 1445/1585/85 |
| A-turbo-c8-baseline | completed | 9853 | 15878.60 | 15905.77 | 20.31 | 113.13 | 72.57 | 117.63 | {} | 1752/1931/123 |
| A-turbo-c8-revised | completed | 9853 | 15878.60 | 15905.24 | 21.22 | 121.41 | 74.63 | 129.02 | {} | 2165/2322/114 |
| B-all4-c4-baseline | completed | 10240 | 15484.70 | 15922.26 | 82.31 | 75.50 | 11.95 | - | {} | 0/0/0 |
| B-all4-c4-preload | completed | 10240 | 15484.70 | 15899.88 | 13.63 | 113.14 | 45.22 | 121.12 | {} | 378/447/52 |
| B-all4-c4-preloadprofile | completed | 10240 | 15484.71 | 15897.37 | 12.48 | 91.62 | 43.36 | 97.86 | {} | 378/447/52 |
| B-all4-c4-queued | completed | 10240 | 15484.70 | 15923.83 | 142.70 | 71.03 | 14.00 | - | {} | 0/0/0 |
| B-all4-c6-baseline | completed | 10240 | 15657.35 | 15934.79 | 137.67 | 77.46 | 10.90 | - | {} | 0/0/0 |
| B-all4-c6-preload | completed | 10240 | 15657.36 | 15913.66 | 19.83 | 117.44 | 46.75 | 129.29 | {} | 573/719/96 |
| B-all4-c8-baseline | completed | 10240 | 15830.01 | 15965.16 | 193.24 | 73.87 | 10.41 | - | {} | 1/1/0 |
| B-all4-c8-nocopy | completed | 10240 | 15469.99 | 15942.17 | 192.78 | 64.07 | 10.41 | - | {} | 0/0/0 |
| B-all4-c8-preload | completed | 10240 | 15830.02 | 15923.70 | 24.52 | 120.45 | 49.40 | 133.19 | {} | 653/829/126 |
| B-all4-c8-preloadnocopy | completed | 10240 | 15470.00 | 15910.75 | 26.45 | 163.49 | 52.61 | 162.94 | {} | 0/0/0 |
| B-all4-c8-preloadprofile | completed | 10240 | 15830.02 | 15923.70 | 26.36 | 103.28 | 44.41 | 115.82 | {} | 653/829/126 |
| B-q8-c4-baseline | completed | 10240 | 15824.15 | 15903.95 | 111.25 | 72.11 | 8.92 | - | {} | 0/0/0 |
| B-q8-c4-preload | completed | 10240 | 15824.16 | 15895.59 | 13.19 | 103.85 | 44.50 | 107.70 | {} | 503/587/51 |
| B-q8-c6-baseline | completed | 10047 | 15878.99 | 15895.45 | 185.63 | 61.05 | 8.09 | - | {} | 27/28/1 |
| B-q8-c6-preload | completed | 10047 | 15878.99 | 15899.30 | 17.52 | 85.27 | 43.32 | 95.40 | {} | 627/742/74 |
| B-q8-c8-baseline | completed | 9805 | 15878.48 | 15878.48 | 262.02 | 50.32 | 7.65 | - | {'7': {'generated': 250, 'finish': 'stop'}} | 0/0/0 |
| B-q8-c8-preload | completed | 9805 | 15878.48 | 15897.80 | 23.48 | 63.32 | 35.32 | 62.78 | {'3': {'generated': 73, 'finish': 'stop'}} | 781/906/87 |
| B-turbo-c4-baseline | completed | 10240 | 15793.24 | 15898.59 | 107.08 | 41.67 | 8.97 | - | {} | 106/126/17 |
| B-turbo-c4-preload | completed | 10240 | 15793.23 | 15898.96 | 13.18 | 57.22 | 33.02 | 58.25 | {} | 136/198/48 |
| B-turbo-c6-baseline | completed | 10084 | 15879.00 | 15879.00 | 179.18 | 47.50 | 8.23 | - | {} | 121/157/27 |
| B-turbo-c6-preload | completed | 10084 | 15879.00 | 15898.32 | 18.72 | 62.79 | 35.65 | 65.47 | {} | 403/499/76 |
| B-turbo-c8-baseline | completed | 9853 | 15878.59 | 15891.29 | 240.32 | 51.02 | 8.34 | - | {} | 195/243/36 |
| B-turbo-c8-preload | completed | 9853 | 15878.60 | 15900.55 | 24.76 | 64.12 | 36.20 | 67.49 | {} | 623/758/116 |

## Root-cause audit

Paths in this section are repo-relative. `U` below means `third_party/upstream/engine/src/poly`; `BCD` means `features/batch-copy-draft/src`; `TQ` means `features/turboquant-kv/src`; `LQ` means `features/leapquant-v3/src`.

### Regression: separate throughput, physical work, and scheduler rounds

**Root-cause millisecond budget — observed.** ms/8 emitted = 8000/rate, not ms/scheduler round. “Post” is after final BADM through last BDONE; “full-C” ends at first BDONE. Rates and deltas use unrounded Stage-1 JSON. Report the two B comparisons separately.

| C=8 window | Copy tok/s | Nocopy tok/s | Copy loss | Copy ms/8 emitted | Nocopy ms/8 emitted | Extra ms/8 emitted |
|---|---:|---:|---:|---:|---:|---:|
| A revised, full-C | 157.216 | 237.819 | −33.893% | 50.886 | 33.639 | 17.246 |
| B warm, post-admission | 120.449 | 163.487 | −26.325% | 66.418 | 48.934 | 17.485 |
| B warm, full-C | 133.191 | 162.941 | −18.258% | 60.064 | 49.098 | 10.966 |

**Root-cause millisecond budget — active-copy profiles.** Normalize each decode ledger's actual phase ms by `C / number of generated tokens strictly after final BADM` (including retirement tail). All entries are ms per C emitted, **not marginal savings**; for these phases kernel sum = union. Shared includes e.g. Q8 projections/output and MoE kernels not recognized by the report classifier; residual includes runtime, waits, copies and any gaps, not just host execution. Rounding independent.

| Profile | Emitted | Dispatches | MoE identifiable | Shared / unattributed | GDN incl. identified snapshot | Attention | YaRN + norm | Wall − GPU union | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A C4 original | 1600 | 531258 | 6.603 | 8.201 | 1.642 | 1.378 | 0.349 | 9.079 | 27.253 |
| A C4 revised | 2044 | 547390 | 6.386 | 6.953 | 1.465 | 1.323 | 0.339 | 7.395 | 23.860 |
| A C8 original | 3687 | 991420 | 12.346 | 13.143 | 2.898 | 2.629 | 0.660 | 30.827 | 62.503 |
| A C8 revised | 4088 | 1078813 | 12.365 | 12.968 | 2.904 | 2.621 | 0.656 | 30.022 | 61.536 |
| B C4 warm | 1020 | 429382 | 6.404 | 10.094 | 1.960 | 2.929 | 0.350 | 21.924 | 43.661 |
| B C8 warm | 2040 | 585003 | 12.596 | 14.035 | 3.132 | 5.672 | 0.677 | 41.348 | 77.460 |

The `norm calls / 80` candidate in the archive is **falsified as a global step count**: A C8 original/revised 739/803 >511, B warm C4/C8 395/447 >255. After final BADM, the last-retiring slot has already picked its admission token and must emit at least one per ordinary scheduler call; no refill or zero-output successful round. To localize the error, reconstruct complete full-C rounds from BT emissions: slots strictly ascend across distinct active slots, and a slot emits one or two consecutive BTs; a decreasing slot number starts a new round. Join each first BT in these groups to the next group's first BT, drop the last group, and clip CSV kernel starts on the same host monotonic clock. For A C4 original/revised there are 56/277 intervals, with 4480/22160 norms (80/round); A C8 original/revised 76/306 intervals, 12160/48960 (160/round); B warm C4/C8 153/156 intervals, 24480/24960 (160/round). Timestamp jitter moves a few dispatches across individual boundaries, not across the aggregate. In the revised/warm C8 profiles, GDN layer grids split into 4+4 or 3+5 sequences (B C4 mostly 2+2); the ledgers use `MmvqSlots`, not `MmvqIds` (and no `route_kernel<8>` in those three decode phases). Revised A C4 has 30 GDN launches and 40 GPU `route_kernel<8>` per round in the clean clip instead. This is independent evidence of the engine's split path, not a second speculative forward pass.

The unprofiled equivalent BT-round comparison (drop last group; first BT to next first BT, no prompt or retirement tail) gives A revised C8 **3490 BT / 305 rounds = 1.43033 BT/slot/round**, **64.156 ms/round** vs nocopy **1.00000**, **33.550 ms**. B warm C8 **1639 BT / 156 rounds = 1.31330 BT/slot/round**, **76.712 ms/round** vs **1.00000**, **48.569 ms**. Thus the active copy rounds cost ~1.91× and ~1.58× respectively, above the ~1.43× and ~1.31× output gains even before window-boundary differences. This is observational, not a paired identical-token ablation.

1. **The main structural break is whole-graph/card routing → split host-routed work; graph-key churn is separate.** `U/engine.cpp:5594–5628`, `:7645–7648`, `:7678–7734` require card routing, all fixed/card-supported layers and compatible scratch for whole-step graph replay. `:7741–7759,7780–7844` uses two sequence-preserving halves only for `!card && !all_cached()` (among other gates); per half route/host MoE, device dispatches, events and logits replace the one whole path. Verified half-grid/dispatch evidence above means *live* full residency did not hold in those active-copy clips even though INFO showed 10240 at load. `cover()` can shrink on advance (`:1677–1724`), a read can grant staging space and later try to give it back (`:2794–2843`, `:8445`), and `mind_card_vram`/graph room can resize (`:2695–2733`, `:7072–7095`). Not all paths are enabled on HIP (`:4111–4126`); the traces do not identify a specific eviction instant. Do not equate any `axpy` call with a CPU miss; measure slots/IDs and route/half mode. Independently, even on-card `wkey` encodes R, per-row slot, room, snapshot and guesses (`:7684–7694`); split/layer graphs encode half offset, row shape and snapshot pattern (`:7759–7779,7850–7868`). Variable masks can produce up to `2^C` pair subsets per fixed cohort/room before other key dimensions. No source condition globally disables graphs for copy: the evidence supports loss of whole-graph shape in those clips, plus a credible expensive capture/key-churn mechanism. Stage 1 did not trace graph create/launch/failure APIs; do not charge all wall-minus-union to graph break.
2. **Rows are `R=C+p`, not mandatory `2C` compute.** `BCD/seams.cpp:136–150,244–265` enables `batch_mtp` scratch, supplies `-1` for unpaired slots, and falls through with no pairs. `U/engine.cpp:7572–7593,7649–7675` creates one extra row per pair, not placeholders. Peak `p=C` and wider logits/positions, routing tables and full snapshot arena are real; fixed backend tiles can waste lanes. `U/engine.cpp:4685–4689` tiles native linear products at eight rows, so `R>8` forces a second pass for affected projections even without padding; a split pass separately streams backbone/output for each half. `:5676–5689` only groups card expert IDs for `8R≤64`; `R>8` loses this pregroup path even if full residency is preserved. `R≤16<32` for the tested C; copy did not switch into 32-row prompt MMQ merely by doubling rows (`runtime.hpp:30`, `engine.cpp:4694,7555`). A C8 profile `ov_saw_skinny<false>` count 42460 (984.02 ms) with matching merge (207.21 ms); warm B C8 21670 (1257.95 ms) plus 21670 merges (103.75 ms). Split GPU profiles are not nocopy deltas.
3. **Commit is unconditional for a verification call, restore is not.** `BCD/seams.cpp:268–301` keeps one row on rejection/terminal, two only after first match and continuing; bonus is emitted by the checked guess's logits and may match the second proposal but is not a third computed row. `U/engine.cpp:7589,7938–7948,7964–8005` assigns a snapshot only to paired anchors, walks all active sequences in `keep_step`, and restores `rec_n_*4` bytes only when `k<m`. `draft_==nullptr` avoids native draft replay and hn copy inside `keep_step`; `:7668–7675` nevertheless copies embedding-width outputs to the sink for **each** row when `guesses` is non-null, including unpaired rows (8 KiB/row payload plus one request; not measured wall). `LQ/seams.cpp:195–218` and `LQ/gdn_leap.hip:625–631,965–986` write conv and packed snapshot before second row. Per concurrent run, A revised C8 `p=1412` pair events, 158 rewinds and 1254 committed bonus-producing pairs; B warm C8 `585`, `126`, `459`. Those counts imply full-state snapshot payloads of 57.713/23.911 GB written and 6.458/5.150 GB restored over the respective counted concurrent events (one direction; source+destination doubles copy traffic before cache reuse). Rejected or terminal first proposals both count as rewind. No matched SDMA/API profile exists; keep/rollback ms cannot be isolated from kernel sums or GPU gaps.
4. **Attention work multiplies on paired slots, not the whole batch.** One scan and merge per physical SAW4 row; `2(C+p)` launches/layer, `4C` worst case vs `2C` nocopy, before F32 norm/store/WHT. The two C8 profiles' scan+merge totals above are **1191.23/1361.70 ms aggregate**, or **2.331/5.340 ms per 8 emitted** in the respective ledger phases; assigning all to marginal copy would overcount. At stage start, fit per-round phase times with identical C, position, expert IDs and sequence tokens, separately toggle graph capture/replay, `p=0/1/C`, rollback mask, and split/fused scan while keeping greedy choices fixed. Require HIP API and copy interval union, actual steps and executed graph IDs; only that A/B can assign exact nonoverlapping marginal milliseconds.

### Parity: first differing token, not just early stop

Compare full ID tuples including the admission `T`, not just stream lengths. Read raw `result.json` from both arms for each prompt set. Indices below are **one-based tokens in zero-based slots**.

| Matched prompt set | Slot | First differing token | Copy ID / nocopy ID | Final count copy / nocopy |
|---|---:|---:|---|---|
| A original | 2 | 4 | 97666 / 95945 | 111 stop / 512 length |
| A original | 4 | 12 | 95871 / 96328 | 512 length / 307 stop |
| A revised | 2 | 18 | 119422 / 132537 | 512 length / 512 length |
| A revised | 4 | 12 | 95871 / 96328 | 512 length / 307 stop |
| B warm | 2 | 1 | 97001 / 108286 | 256 length / 256 length |

All eight slots differ in each comparison; A unchanged slots' first mismatches persist across the corpus substitution (slots 0–7: 14,15,4→18,11,12,15,57,3). Revised slot 4 did not become a new failure; revised slot 2 just stopped masking it. `BCD/seams.cpp:271–297` always emits the *target verifier* `picked` even on rejection, and compares proposals with that target, so acceptance alone guarantees neither scalar/nocopy parity nor state rollback correctness. Shape/mode can change the greedy target: host/device routing and reductions (`U/engine.cpp:7645–7648,7746–7780,7882–7909`), live cache identity, and sequential GDN update/rollback (`LQ/gdn_leap.hip:578–631`; saved recurrent position in `U/engine.cpp:7964–8005`) can change an anchor/bonus or the next state; each numeric drift can amplify at the next argmax. SAW4 already tries to hold per-row arithmetic fixed, and `BCD/seams.cpp:196–205` refuses exact room-bucket boundary pairs; neither is proof of equality throughout the model. B warm slot 2's first token is read by `Session::generate` before that slot's first batch verifier (`U/main.cpp:1571–1631,1676–1697`), so one common pairing/rollback bug cannot explain the entire dataset. Preserve identical prefix, expert slot IDs, prompt packing, seal decisions, seed, and position; bisect first drift with teacher-forced `feed`: compare admission logits, pre/post per-layer activation digests and routed IDs/weights, `R=C` vs `C+p` anchor, bonus vs next ordinary step, then rejected-state/next-row identity. Stage 1 establishes **non-parity** and the source paths that can diverge, not the first causal tensor or a proven state corruption.

### T-196: lost BCO completion, then decode during fragmented admission

`U/main.cpp:1256–1279`: BCO is one-shot, scoped to the next line. `:1581–1598`: accept valid idle, distinct, text-only co-reads iff the running sum `n_lead + Σ(n_co−1)` fits `max_read()`. This guard **does not bind for the Stage-1 model**. `U/engine.cpp:3842–3845`, `U/engine.hpp:77,312,327`, `U/runtime.hpp:38`, `U/qwen35.hpp:41`: `rows_=1024`, one residual stream, D=2048; `max_read= floor((2 GiB/(1×2048×4))/1024)*1024 = 262144`. C4/6/8 B sums 65,533/98,299/131,065. The true first `read` at C8 uses 8192 + 7×16383 = 122,873 rows. Keep this bound: larger real cohorts or >32K slots can hit it; then chunk/co-schedule with aggregate bound, never raise it blindly.

`U/main.cpp:83,456,469–471,488–499,1602–1605`: idle `kPiece=8` bounds the lead read to 8192. First long piece consumes the co-reads **and clears the vector**; next text piece overwrites `co_done=true` with false. `Engine::read` preserves the internal positions (`U/engine.cpp:8307–8353`), but `U/main.cpp:1629,1699–1724` skips the co-slot final-token step/publication (`BCOK`, held IDs, first logits); normal follow-up BGEN then finds no prefix in `Slot::held` (`:1177–1192`) and rereads it. A's 4095-token lead prefix fits one idle piece, publishes `BCOK` for all secondaries, and resumes in-place; B cold has zero BCOK. Observed B C8 slot 0 reports **75,292.1 ms** prompt vs warm first 16383-token preload **9,501.1 ms**; subsequent cold slots report another ~12–14 s each (`stdout.log`). B C4 first cold prompt 36,588.4 ms. This matches the lost-publication path, not rejection at `max_read`. Ignoring cancellation would be incorrect: preserve success only for completed co-reads, clear it on rollback, and finalize each exactly once.

With active slots, `U/main.cpp:1208–1233,1604` goes to one 1024-row call/piece and spends up to half of each piece's time decoding active requests. B cold observed C4 and C6 `BADM0→BDONE0→BADM1…`; C8 mostly one (`active=1` 720 pair-traced steps, one `active=2`; BADM4 precedes BDONE3). All C cold `full_c_wall=0`; 73.87 tok/s C8 is last-tail, not concurrent. Warm preloading hides fresh reads but does not eliminate copies: `from_slot` and the normal admission each copy through sequence 0 (`U/main.cpp:1177–1192,1676–1697`; `U/engine.cpp:1648–1674`; `TQ/seams.cpp:639–679`). C8 warm `DONE` prompt 33–40 ms per final token, but BADM takes seconds; trace `trim`, GPU waits and VMM separately, not “24.5 s of prefill” or “24.5 s of KV copy”. Batch final picks in place and preserve fairness for refill, without switching the workload to a warm run.

### T-175: Hachi is bypassed; skinny SAW4 is present but not batched

`TQ/seams.cpp:516–525` returns the original head key for `--batch`; `:1300–1312` routes `rows_of_` to `attn_rows`; `:992–1008` invalidates stale slot metadata rather than sealing or decoding through Hachi. Per-slot `:1045–1074` maps/rebinds dense caches; `:1079–1122` supplies row descriptors to `attend_seqs_turbo3`. That wrapper (`TQ/attention_overhaul.hip:1964–2005`) selects its fast loop for SAW4 even beyond 4096 keys; the Stage-1 parity adaptation splits each `m=2` descriptor into two `tokens=1` dispatch pairs using `first=t` and one device position, with disjoint output offsets. `:1480–1518` chooses `ov_saw_skinny<false>` for long single-Q and `:830–859` packs its query; the existing `ov_saw_split<Tokens>` at `:1013–1049` shares packed KV loads for up to four Q but has different score/split arithmetic and is not taken for that paired batched arm. The generic `grid.z` fallback at `:2006–2031` is not that parity path. Thus “bypasses skinny Q-tiling” means no shared load across paired Q and no slot-batched skinny dispatch, **not** absence of packed single-Q skinny (captured in all six ledgers). BFLA is prefill-only here, eager prompt slices at `TQ/seams.cpp:1306–1325,1372–1468`; `TQ/bfla_prefill.hip:672–718` uses a causal grouped plan and dense drift checks, not a BGEN decode route. Hachi has an existing single-sequence deferred seal/merge (`TQ/seams.cpp:1211–1284,1478–1514`; `TQ/hachi_attention.hip:4245–4446`) but cannot be enabled in batch by a flag alone. Bank/scale selection, YaRN-transformed keys, copy/reuse generations, holes, and graph identity must move together.

## RX 6800 roofline [INFERENCE]

[AMD RX 6800 specs](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6800.html): gfx1030/RDNA2, 60 CUs, 512 GB/s external GDDR6 (=512,000,000 B/ms), 32.33 TFLOP/s vector FP16 (use 32.3 here), 16.17 TFLOP/s vector FP32, 128 MB Infinity Cache, 16 GiB physical VRAM. FL/byte balance is 63.086 (FP16) and 31.582 (FP32). CU count constrains grid utilization, not an extra multiplier on the peak. Packed integer DOT and special functions aren't FP16; treat scalar-equivalent FLOP rates as work comparisons, not measured instruction issue. One GiB=2³⁰ B; one GB=10⁹ B.

### Work and bytes: one full-C reference round

Model constants are from the read-only GGUF tensor directory referenced by the Stage-1 `--model` arg, using the same metadata/row layout as `U/engine.cpp:1897–1944,1975–2013`, `U/qwen35.cpp:75–100,145–178`, `U/runtime.hpp:198–204`. Use actual tensor payload, not the “13.8GiB” filename or expert-reserve rounded MiB. There are 40 layers (30 GDN, 10 full-attention), 256 routed experts per layer (10240 total), top 8 per row, D=2048, expert/shared F=512, 16 Q heads / 2 KV heads ×256, vocabulary 248320. GDN: `s_dim=128`, 32 value / 16 key heads, inner 4096, conv width 8192, kernel 4. FMA = 2 scalar-equivalent FLOPs.

| Term | Exact payload/equation | Consequence |
|---|---|---|
| Routed MoE | Sum of GGUF gate/up/down payloads: `4,081,057,792 + 4,043,309,056 + 4,229,955,584 = 12,354,322,432 B`; each layer's `e_l=(gate_l+up_l+down_l)/256`. `M=Σ_l U_l e_l`, where `U_l` is unique routed IDs; `8≤U_l≤min(256,8R)` with R true rows. `E=8Σe_l=386,072,576 B` for one row or perfect fanout. | `F_M=2×40×8×3×2048×512×R=2,013,265,920R` FLOP; no-duplicate traffic `E R`. This is not the 11811 MiB allocated arena: slot padding by the LCM of block byte sizes and tails are in `engine.cpp:2379–2390`. |
| Dense backbone and lm-head | Q8_0 is 34 B/32 values; GDN projection values `30×2048×(8192+4096+2×32+4096)=1,010,565,120`; full-attn projections `10×2048×(8192+512+512+4096)=272,629,760`; shared experts `40×3×2048×512=125,829,120`; F32 router `40×2048×256=20,971,520`; Q8 output `2048×248320=508,559,360`. | `W_core=1,580,974,080 B`, `W_tail=540,344,320 B`, `W=2,121,318,400 B`. `F_lin=5,890,375,680R` including routed MoE. Weight stream factor is 1 ideal; projections in chunks of at most 8 and rescans in halves make the baseline larger. Omitted small norms, activations, scale/dequant, SwiGLU, vocab argmax and embeddings make the floor optimistic. |
| Dense SAW4 | 528 B/KV row = `256 K + 8 K-scale + 256 V + 8 V-scale`; `A=5280Σ_s[m_s L_s+m_s(m_s−1)/2]` bytes for separate scans, where `L_s` is visible keys for anchor (incl. self), `m_s=1 or 2`. | At `m_s=1,L_s=L`, `A=5280CL`. 4×16×256×10 = 163840 scalar FLOP/key/Q for score/value only; softmax, WHT and quantization additional. Bucket size determines launch plan, not bytes for invalid keys (`attention_overhaul.hip:830–835,1492–1517`; `engine.cpp:6892–6899`). |
| Q-tiled SAW4 (same causal semantics) | `A_tile=5280Σ_s(L_s+m_s−1)` with one packed read per slot and per distinct key (Q tile within slot, not sharing between slots). Same FLOP geometry as above. | Avoid `5280 pL` logical bytes for equal-length paired anchors, plus scan/merge launch fanout: group both Q and independent slots, stages targeting two launches per layer instead of `2R`. Packed query math and causal masks must be preserved; cannot substitute approximate multi-Q for exact parity. Split record R/W ≈ `2×4×258×16×s×R×10` B logical at `s` splits, 16.125 MiB/layer across eight rows at `s=64`; cache reuse and fewer splits change DRAM traffic. Use measured counters, not a second charge for all that scratch. |
| Packed GDN/state | `G=30×[32×39504 + 3×8192×4]=40,872,960 B/slot` (38.979 MiB), FP32 equivalent `65,863,680 B`. State head body does three matrix-dot/update walks with ~7 arithmetic ops/cell/row before journal replay, commit, conv and output norm: `F_G=7×30×32×128²×R`. | Nominal logical mutable traffic: one compact read per slot per call (may reuse second row), ordinary journal+conv writes about `J=30×[32×(512+4+4)+8192×4]=1,482,240 B/row` before commits. Avg-of-0..15 journal read gives about 37,153,920 B/slot incl. conv reads; budget rounds up to full G. `U/engine.cpp:3860–3861` reserves `(C+1)G`, 194.897/272.856/350.815 MiB. Current snapshots add ~`2Gp` read+write and restores add `2Gr`; fused cached reads can make less DRAM traffic. For an exact undo/staged commit only save overwritten bytes; a regular non-boundary journal transaction uses O(J), but a window boundary can rewrite state and needs exact alternate storage/rollback. Do not copy all states every round. |
| YaRN + head norm | 18 heads ×32 rotated pairs ×10 layers per physical row; ordinary traffic model `2×4×256×18×10×R=368640R` B for head activation R/W, plus small weights. An equivalent scalar mix/rotation model of 12 ops/pair gives 69120R FLOP, excluding normalization, pow, trig. | `features/yarn-rope/src/yarn.cpp:134–158` and `include/yarn_rows.hpp:10–19` fan out per row and preserve `turns[2r]`; `U/kernels.cu:1452–1495,4104–4106` applies factor2/scale0.5, ramp [14,22], mscale 1.069315 for the audited base configuration. One batched launch for Q and one for K per layer, same phase and FP32 ordering. Fused norm+YaRN times are in ledger, not standalone YaRN arithmetic time. |
| Host/graph | `T_gap=T_wall−union(kernel intervals)` in profiler; theoretical launch/capture overhead is not a GPU bandwidth term. Practical model budgets `H=3.0 ms/round` for synchronization, remaining compute, launch/graph work and unmodeled traffic. | Stage-3 budget, not Stage-1 measurement or hard physical minimum. No capture, logging or driver wait may be charged twice. Cross-thread route wait and queue gaps are observable against HIP/OS API timestamps. |

`LQ/seams.cpp:74–126,195–218`, `LQ/gdn_leap.hip:553–631,965–986`, `features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp:13–73` and `U/kernels.cu:2951–2966` give the recurrent layout/action. `TQ/seams.cpp:714–715,773–803`, `TQ/attention_overhaul.hip:88,811–838,1013–1049,1480–1518` give KV planes and scan shape. At C8 with eight physical rows and 4096 keys with 64 splits the record equation is **169,082,880 B total across 10 layers** (16,908,288 B/layer); at C8 and 16384 with 256 splits **676,331,520 B** (67,633,152 B/layer). Caches and changed partition can absorb much of this logical scratch; it is not the same as KV bytes.

### Hachi: decode traffic and physical commitment are different

Let sealed prefix `D`, sink+recent `X=64+128=192`, middle `M=D−X`, EB retained `e=ceil(ρM)` (`ρ=0.30–0.50` by default if the observation route permits), and `L≥D`. For post-YaRN 64 rotated dims, rank K80, rank V96, two complementary KV heads, one SCB+one EB, the **logical** scan input for one slot/layer is `528(X+L−D) + [80+96+64+3×2] M + 268e` B plus SCB bases/means `4(192×80+256×96+2×256)=161,792 B` if read once. `268=264` SAW4 bytes for one head + 4 B retained index. Work (score+value only) is `4×16×256×(X+L−D) + 2×8×(80+64+96)M + 4×8×256e` scalar-equivalent FLOP per Q/layer, plus K query projection and V output reconstruction `2×8×[192×80 + 256×96]`, softmax/merge, masks and WHT. Multiply by 10 and sum over slots/queries; with same-slot Q tiling, charge prefix traffic once, work for every query and only each query's causal tail. Independent slots cannot share KV data. Disjoint exact/SCB/EB partitions can give underfilled waves or duplicate loads, so this is not a measured Hachi speedup.

For *allocated* bytes use `factor_code_bytes=ceil(M/32)×ceil(rank/4)×128` and 16-byte alignment per bank member, including 4-byte cutoff. (`features/turboquant-kv/include/hachi_gpu.hpp:37–50,100–115,283–289`; `TQ/hachi_attention.hip:3606–3649,3678–3690,3804–3897,4245–4446`.) One pair of slot/layer examples: 4K banks 1,537,652–1,746,692 B; 16K banks 5,548,364–6,416,132 B. Use 50%-EB capacity as the planning bound. Multiply by `10C` to obtain the Hachi bank-only bytes in the table; add the live tail and all other workspaces separately. Banks are **not** substitute raw KV rows unless each head is accounted for.

`TQ/seams.cpp:773–803,1251–1277`, `TQ/vmm_kv_plane.hip:327–363,365–424`: only two 256 B/row code planes are punchable (not the two 8 B/row scales); 2 MiB recommended BO = 8192 rows/plane. At D=4096 zero BOs can be punched. At D=16384 two per plane = **8,388,608 bytes/layer** released. Subtract the 50%-EB bank: **+1,972,476 B/layer** before tail changes; with two *new* tail BOs the incremental change is **−2,221,828 B/layer** and stock `SealBudget::admits` correctly declines. Compare equal tail frontiers, explicitly commit the next live BO (needed for the first new row even in dense) before planning, and count that allocation on both sides; do not make a negative net look positive by changing the baseline. Seal at matched 16K frontier before the graph issues a query across punched pages; a 16385 frontier changes the bank by 8006 B/layer even with the same released BOs. Prove a safe two-head seal, per-slot graph/ownership epoch, recommit/fallback only before any referenced address can be used, and protocol copy/reset semantics. `copy_seq_turbo` aborts on a punched source, `run_attn` refuses dense reads through holes (`TQ/seams.cpp:639–695,1324–1332,1501–1509`), and EB dropping rows is not reconstructible as the original dense cache. Use ownership transfer/immutable shared versions or a quality-approved representation with explicit lifetime; never just remove the guard.

### Physical bound and practical execution envelope

Per-scheduler-step hardware inequality for known DRAM bytes and FLOPs: `T≥max(B_dram/512e6, F_fp16/32.3e9, F_fp32/16.17e9)` ms. For the **state-preserving native-weight/dense-SAW4 algorithm** use an absolute, deliberately optimistic compulsory-traffic bound: `B_min=W+E+A−136 MiB`. It assumes all routed IDs identical across slots, perfect per-matrix reuse, no activations/temporary/recurrent traffic and credits 136 MiB starting hot for last-level and smaller caches (more than AMD's advertised 128 MB Infinity Cache). For a hypothetical alternative codec, use its actual unique payload instead of `A`; dropping `A` entirely still leaves the weight-traffic floor `(W+E−136 MiB)/512e6=4.619 ms`. These bounds do not assume weight DRAM bytes for every access on a cache hit, or claim a universal law for changed weights or a wholly different algorithm. For fully paired Q-tiled SAW4, the same optimistic payload bound is `B_min+5280C`; the score/value term is `163840C(2L+1)` and linear/GDN/rotary terms use `R=2C`. This is a physical floor for a two-row verifier step, not a practical promise of 2C useful outputs. The scalar-equivalent FP16 column is the arithmetic comparison for one ordinary round, not an assertion that IQ, fp32 and transcendental ops all run at FP16 peak. In this optimistic regime the DRAM bound dominates. For a verifier add extra row work and use `1000(C+accepted_first)/T_round` (not `1000C/T_round`) when converting to tok/s; a perfect-pair best case can emit up to 2C but still must do every required target-row computation.

| Visible keys × slots | Dense KV B/step, one Q/slot | Two Q/slot separate scans B | Two Q/slot tiled B | Hachi bank-only 50% EB B | FP16 work equiv. ms, one Q/slot | DRAM physical min ms, dense | Dense hardware ceiling tok/s, one Q/slot |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 × 4 | 86,507,520 | 173,036,160 | 86,528,640 | 69,867,680 | 0.826 | 4.788 | 835.5 |
| 4096 × 6 | 129,761,280 | 259,554,240 | 129,792,960 | 104,801,520 | 1.239 | 4.872 | 1231.5 |
| 4096 × 8 | 173,015,040 | 346,072,320 | 173,057,280 | 139,735,360 | 1.652 | 4.957 | 1614.0 |
| 16384 × 4 | 346,030,080 | 692,081,280 | 346,051,200 | 256,645,280 | 1.076 | 5.295 | 755.5 |
| 16384 × 6 | 519,045,120 | 1,038,121,920 | 519,076,800 | 384,967,920 | 1.613 | 5.632 | 1065.3 |
| 16384 × 8 | 692,060,160 | 1,384,162,560 | 692,102,400 | 513,290,560 | 2.151 | 5.970 | 1339.9 |

**Practical model.** Lock a stronger, explicitly falsifiable engineering envelope than the all-experts-identical roof: no cross-slot sharing credit for the anchor rows, stream the whole backbone once, keep all experts on card and include one packed GDN stride per active slot. `B0=W+C(E+G)+5280CL`. At `λ=p/C=1/4`, charge 80% of another independent expert payload per paired row (only 20% repeated/shared across the pair; hypothesis), one new KV row (`5280`), and conservative full-state-equivalent snapshot traffic even if a selective implementation goes lower. Set `a1=0.85` (per checked **first** row both accepted and continues), `r=(1−a1)p`, `Bp=B0+p(0.8E+5280+2G)+2Gr`. Compute `t0=B0/(0.75×512e6)+3`, `tp=Bp/(0.75×512e6)+3`, `Q0=1000C/t0`, `Qp=1000C(1+a1λ)/tp`. 384 GB/s (75% of peak) is a target efficiency for combined critical streams after the routing/tiling fixes, not a measured card bandwidth. Planning traffic includes neither dense rescanning nor Hachi KV savings; Hachi may help subject to sealing cost/quality and VRAM gates. No measured expert-reuse histogram or effective bandwidth for matching windows exists in Stage 1. Meter both before and after the interventions. Modest distance from the *practical* envelope (92–94% below) is intentional, not a performance waiver.

| Tier, C | Practical ms no copy / verify | Practical nocopy tok/s | Practical verify tok/s | Model copy gain | Locked full-C / practical verify |
|---|---:|---:|---:|---:|---:|
| A 4 | 13.197 / 14.246 | 303.1 | 340.4 | 12.32% | 94.0% |
| A 6 | 15.533 / 17.107 | 386.3 | 425.3 | 10.10% | 94.1% |
| A 8 | 17.870 / 19.968 | 447.7 | 485.8 | 8.51% | 92.6% |
| B 4 | 13.873 / 14.922 | 288.3 | 325.0 | 12.73% | 92.3% |
| B 6 | 16.547 / 18.121 | 362.6 | 401.5 | 10.72% | 93.4% |
| B 8 | 19.221 / 21.319 | 416.2 | 455.0 | 9.32% | 93.4% |

**Sensitivity and exact net gain.** Match a cohort, token stream, positions, expert set and decode-active schedule (no refill gap); include no-offer rounds. If `K` ordinary anchor rounds/slot become `N` speculative rounds with `A1` accepted-first-and-emitted-bonus events, then `CK = CN+A1` on a complete fixed-C slice with equal outputs. For measured mean round walls `T0` and `Ts` (incl. proposal, shape, graphs, commits/rewinds),

$$S_{\rm spec} = \frac{Q_s}{Q_0}-1 = \frac{1+A_1/(CN)}{1+(T_s-T_0)/T_0}-1.$$

Take `p̄` across **all** N rounds, `λ=p̄/C`, `a1=A1/(N p̄)` (`A1=0` when no offers). Strict break-even is `Δ/T0 < a1λ`, not `Δ/T0 < accepted/offered`. On fixed windows with varying occupancy, use exactly `(U_s/T_s,total)/(U_0/T_0,total)−1` with **observed** emitted token counts and elapsed totals, not C times a tail average. At the planning point `a1λ=0.2125`, ≥5% gain requires `Δ/T0 ≤ 1.2125/1.05−1 = 0.1547619`. The A/B C8 modeled overhead ratios are 11.74%/10.92%; budget about 0.67/0.88 ms/round respectively before the 5% gate is lost. No offers ⇒ no speedup; same-run Stage-3 paired gate must show positive verified output saved and real net win, not disable drafting. B's `653/829=78.77%` counts second-check matches; `459/585=78.46%` is bonus yield per paired event, and neither ratio tells `λ`. If masks are sparse, group opportunities across the cohort, choose a parity-safe shape with lower measured marginal overhead or skip a costly pair; do not inflate acceptance by suppressing the actual eligible workload. At C8 with zero incremental reuse (100% instead of 80% expert bytes) the model costs another `0.2×2E/384e6=0.402 ms`, still inside the C8 5% budget; doubling journal restore or doing a second `W` pass is not free.

**Prefill and capacity checks.** Exact dense score/value work for fresh length `L` is `163840×C×L(L+1)/2`; planning fresh input work is this plus `CL×(4,873,256,960+110,100,480)` equivalent ops, excluding all but one tail logits row per prompt, BFLA selection/conv/commit overhead and GEMM format costs. At A 4/6/8 this is 87.146/130.719/174.292 TF equivalent; at B 414.556/621.833/829.111 TF. At the proposed cold admission caps below the equivalent rates are 11.62/11.88/11.62 TF/s (A), 11.52 each (B), ~36–37% of FP16 peak or ~71–74% of FP32 peak if all equivalent work were FP32. That is a feasibility comparison, not a claimed GPU prefill rate: sparse BFLA can reduce the dense attention term but must keep causal plans/drift fallback, and runtime/pinned-host transfer can limit the result. Preserving one pass through distinct inputs and removing re-prefill are necessary. Warm 16K preparation alone took 36.673/70.063/99.327 s, including individual admission work; it does not license a warm-only Stage-3 cold claim.

Dense KV alone is `528×10×524288 = 2.578125 GiB/slot`; 8 such slots = **20.625 GiB** before model/state/scratch. Even one fully dense 524K slot plus routed expert payload (12,354,322,432 B) and used backbone weights (2,121,318,400 B) needs ~16.06 GiB before other state/scratch; full residency needs compression/reclamation or different occupancy. At the actual 16K C8 prompt frontier, logical raw KV is 660 MiB excluding the service slot and tail. Target full experts over the **specified 4K/16K cells** and separately verify a 524288 configured context and near-limit rotary positions. Do not promise eight populated near-limit slots or treat virtual address reservation as committed memory.

## Locked Stage-3 final targets [INFERENCE]

Same RX 6800, model/precision and corpus IDs, max-context 524288, YaRN factor 2/orig 262144, `--lookup 3`, 512 MiB configured reserve; `all4` stack. 4K A uses revised prompts/512 new tokens per slot. 16K B uses original prompts/256 per slot. Warm is resident `L−1` prefixes prepared separately; cold is newly submitted distinct 16K prompts from an empty session, no preload, hidden warmup, KV reuse or timing restart. Compare on the same tuned backend with only copy disabled for the control. Run three clean, order-balanced pairs per cell; both throughput floors and relative gates use the median of paired rounds/rates, with every run satisfying correctness/residency. Warm prefix preparation includes any sealing performed before arrival and must report its wall time and input work separately; any sealing triggered by the timed request is charged inside E2E. Use native GPU exclusion and stable clocks; profiling runs are separate.

| Workload | C | Full-C decode ≥ tok/s | Post-admission decode ≥ tok/s | Send→last BADM ≤ s | E2E ≥ tok/s | Full-C work budget ≤ ms per C emitted |
|---|---:|---:|---:|---:|---:|---:|
| Tier A revised, 4K cold | 4 | 320 | 300 | 7.50 | 143.08 | 12.500 |
| Tier A revised, 4K cold | 6 | 400 | 375 | 11.00 | 160.20 | 15.000 |
| Tier A revised, 4K cold | 8 | 450 | 420 | 15.00 | 165.60 | 17.778 |
| Tier B, 16K warm | 4 | 300 | 275 | 1.50 | 196.57 | 13.333 |
| Tier B, 16K warm | 6 | 375 | 345 | 2.00 | 238.70 | 16.000 |
| Tier B, 16K warm | 8 | 425 | 390 | 2.50 | 264.91 | 18.824 |
| Tier B, 16K cold | 4 | 300 | 275 | 36.00 | 25.78 | 13.333 |
| Tier B, 16K cold | 6 | 375 | 345 | 54.00 | 26.28 | 16.000 |
| Tier B, 16K cold | 8 | 425 | 390 | 72.00 | 26.51 | 18.824 |

- **Metrics/work conservation:** Full-C denominator is last BADM→first BDONE; numerator is emitted BT strictly inside. Count exact active slots, rounds, offered/accepted first/second, and emissions; all C must be active before any retirement and ≥85% of generated BT must land in the full-C window for each fixed-budget run. Post-admission denominator ends at last BDONE; E2E starts at first cohort send (excludes startup/model load, not work caused by the request). No dummy row/slot counts. Arithmetic: with exactly one admission token per slot and no pre-final-BADM BT, `E2E≥CN/(A_cap + C(N−1)/Q_post)`, rounded **down** as displayed. If BT arrive earlier the actual post-admission count is smaller; the measured E2E gate still applies. Full-C work column is `1000C/Q_full` rounded for display, not a separately rounded pass threshold. Cold must read each prompt exactly once (instrument fresh IDs/rows, no credit for first co-read then reread). Fixed-budget timing uses the same deterministic EOS logit mask in both arms (explicitly labeled; no edits to prompt IDs), only for the throughput replay. Also report unmasked native-workload metrics without conflating them with fixed-budget throughput.
- **Copy beats nocopy:** ≥1.05× paired full-C throughput and strictly higher E2E in every row, ≥0.20 committed bonus BT per active slot-round (sum accepted-first bonus BT / sum active slots, excludes BCO final token picks) over the complete full-C benchmark. Report both arms' rates/rounds, exposed overhead ratio, and prefix/branch digests. Stage-1 comparison of unequal outputs is not a pass. No acceptance target based on double-counted second checks.
- **Residency/VRAM:** `10240/10240` at READY and at every measured prompt/decode stage, zero routed expert CPU/mirror misses, 0 split halves in steady full-C, no graph/allocator fallback, no OOM or device paging/spill; ≤16000 MiB sampled peak plus allocator high-water within the same cap, leaving ≥384 MiB of the 16 GiB board. B C8 baseline 15965.16 MiB had only 418.84 MiB nominal margin and did not verify live residency. Cap persistent verifier recurrent scratch at 96 MiB (C8 saves ≥254.8 MiB vs `(C+1)G`, before other changes). Mixed-shape allocation/rollback tests cover simultaneous journal-boundary proposals: cap Pair work intentionally if needed, not persistent all-slot full-state duplication.
- **Hachi/VMM:** 16K aligned frontier, all active slots exercised simultaneously, physically reclaim net ≥65/95/125 MiB at C4/6/8 vs dense with the **same tail commitment**. Count all 10 layers, real BO handles/bytes, all retained banks/indices, and incremental workspace/fragmentation; log bytes by slot, not one proof extrapolated to C8. The 50%-EB/80–96 rank example gives gross less banks of 75.24/112.87/150.49 MiB before incremental overhead, leaving margin; workspace may be shared only for the same serialized stream or explicitly accounted per launch. Do not require a physical punch at 4K. Require nonzero batched Hachi hits and a real 16K two-head reclaim for each active slot. No bad tail/fallback touches, stale graph/slot state, or incorrect prefix after refill/cancel/reuse. A failed quality seal is not counted as success and never permits a dense read from punched memory.
- **Greedy/zero-seam invariants:** All per-slot IDs and finish reasons bit-identical copy vs nocopy on **unmasked** original and revised Tier A, B cold and warm, all C and refill; exact forced-prefix anchor/bonus and state-oracle equality across score room crossings, both no-offer and all-paired, accept/reject/cancel/EOS and context edge. Compare Hachi-on copy vs Hachi-on nocopy with identical seal plans; separately test compression vs dense: deterministic approved seal policy, finite values, teacher-forced stable top-1 ≥95%, mean KL ≤0.01 and max KL ≤0.10 on a fixed dense-vs-enabled set (softmax distributions, KL from dense to enabled) that includes both prompt tiers, original divergence points and near-limit positions. Lossy EB/SCB is not required to be bit-identical to dense, and may not alter whether a row is treated as a valid speculative continuation relative to its own target. `HERD_MODULES=none`: exactly `0 seam(s) live`, bit-identical greedy output/protocol (apart from timings) vs pinned native build; disabling just copy must reproduce the same optimized ordinary decoder. Distinct slots at positions around 262144 and 524288 must use their own YaRN factors and bounds; a short injected-position oracle is not evidence that eight full-length prompts fit. Separately exercise one real, bounded near-capacity prompt and record its VRAM/residency without applying the nine short-workload throughput gates to it.
- **Continuous refill:** B=4, eight distinct simultaneous arrivals, refill without preloading the next request outside the clock. Report queue-wall generated tok/s, occupancy timeline (cohort metric is not suitable once refills begin), and active request starvation; no canceled/duplicated slot or EOS guessing shortcut. Same EOS-masked workload for throughput; require A ≥120 E2E tok/s, cold B ≥26 E2E tok/s (A two 7.5 s cohort admissions + `8×511/300` s decode would yield 143.08; B two 36 s admissions + `8×255/275` s decode would yield 25.79 before any overlap, so 26 requires ≥0.65 s admission/decode overlap or savings). The elapsed single-cohort floors remain primary; preserve native EOS parity separately. Do not hide queue tail waits in a new measurement window.

## Stage-3 optimization waves (dependency order)

All behavioral changes stay in feature modules; upstream file coordinates are candidate seam locations, never edits. A disabled feature must preserve the official engine output. Fix invariants before speed, then run each ablation at identical corpus/output/occupancy and compare whole wall—not subtract profiler-category time from an unprofiled wall curve.

| Wave | Main scope and hook boundaries | Required isolated success marker |
|---|---|---|
| 0. Parity and measured denominator | `features/batch-copy-draft` `serve`/`step` with boundary counters, `Engine::step`/`keep_step` hook; `features/turboquant-kv` `attn_rows`, `features/leapquant-v3` `gdn_leap`, `features/yarn-rope` existing hooks. Add parity fixture/trace at first differing token; collect HIP graph/cache/copy spans. | Reconcile every BT, frame, pair and keep with the teacher-forced reference; reproduce the mismatch before changing math, then require zero drift. Trace actual executed shape/active routes and exact expert IDs, not inferred `/80`. New instrumentation off in production runs. **No budget credit.** |
| 1. Full cohort and live residency | `features/batch-copy-draft` admission/cohort planner; `Session::generate`/`serve` seams at the audited `main.cpp` boundaries, `Engine::read/end_read/copy_seq` hooks as needed. Keep successful co-read publication across pieces, finish the cohort's last-token/logit/admission work in place, account per-slot VRAM in `turboquant-kv`; pair with resident/scratch policy, no upstream edits. Entry to wave 2 requires planned expert residency. | B cold each prefix read once and all C admitted before retirement; warm no pointless staging through slot 0. Record cache shrink cause in `cover`/`mind_vram`/staging, then reserve/tune scratch so runtime **never** leaves full residency in these fixtures. Check prefix reuse, cancellation and fair B=4 refill. See admission budget; do not claim cold last-tail ms as saved decode time. |
| 2. Whole-step graph and host dispatch | `features/batch-copy-draft` `step`/`Engine::step` and audited graph boundary; `features/turboquant-kv` `head_key_turbo` and per-slot frontier generation. Stabilize descriptors/addresses and reduce plan/key churn without globally disabling graphs or computing 2C real rows. Eliminate per-layer host routing/split in the qualified path. Reuse maps outside capture and invalidate on true identity changes. | One warm steady whole replay or equivalently bounded capture plan, no new captures for existing shapes; C8 gap budget from paired host+device union; observe 40 route layers/round once rather than host-router halves. OOM/invalidation tests prove no stale replay. This wave takes the residual/host-side savings only; use separately clipped GPU time for waves 3–5. |
| 3. Shared SAW4 loads + true batched YaRN | `features/turboquant-kv/src/{seams.cpp,attention_overhaul.hip,bfla_prefill.hip}`, `features/yarn-rope/src/yarn.cpp`/rows adapter. `attn_rows`→descriptor/grid slot+Q-tiled variant of `attend_seqs_turbo3` using skinny query encoding, identical split order or an exact alternative; fuse matching Q/K YaRN row launches without changing phase. | ≤2 SAW4 scan/merge launches per layer for ordinary and paired cohorts (excluding stores/rotation); ≤2 Q/K head-norm+YaRN launches per layer. Coalesced loads across same-slot Q and masked ragged slots without recomputing invalid keys; no FP32/packed-query cast drift. A/B isolates device kernel savings. |
| 4. Transactional Leap / commit | `features/leapquant-v3/src/{seams.cpp,gdn_leap.hip}` + `features/batch-copy-draft/src/seams.cpp`; `gdn_step_seqs`, `conv4` snapshot metadata, `Engine::keep_step`/step picks. Use journal/checkpoint semantics, defer or journal boundary materialization, rollback only truly modified state, drop MTP sink work in copy-only verifier. | Bit-exact rejected state and next logits (including window 15→16, finish/cancel), no full-state steady rollback on non-boundary, ≤96 MiB persistent recurrent scratch. Check full-size bytes/round via copy API events, not an attribution to `leap_gdn_state_seqs_kernel` alone. |
| 5. True-ragged MoE and multi-slot Hachi/VMM | `features/batch-copy-draft` compact verification descriptor and MoE/linear seam on `moe_card`/`native_mmvq_ids`/linear output; `features/turboquant-kv/src/{seams.cpp,hachi_attention.hip,vmm_kv_plane.hip}` seal before capture, independent bank+cutoff per slot, grouped exact/SCB/EB and merged softmax. Stable grouped expert reuse at R>8; tail can share weights without numerical reordering. Integrate VMM and frontiers with admission & graph work from 1–2. | Keep 10240 experts through the full run, one backbone stream and no precision changes; prove expert/weight-stream traffic against the model. Lock valid 16K bank/tail budgets and runtime safety before hole-punching, test hot/cold/queued performance with Hachi time included. Savings here are **MoE/backbone only**; Hachi decode improvements are margin, not counted again over wave 3. |

**Decode milliseconds to recover [INFERENCE]** — exclusive budget allocations per C emitted (not measured ablation results). Start from unprofiled full-C; subtract budgets after the named waves. Credit routing device savings only in Wave 5, separated from Wave 2's host/graph savings. Wave 1 gates routing/shape reliability without claiming an additional decode delta. B cold has no qualifying start window; use the B warm decode budget as the common target, not extrapolated “speedup” from cold tail.

| Tier/C | Stage-1 ms/C emitted | W2 host/graph | W3 attention/YaRN | W4 GDN/commit | W5 device MoE/backbone | Stage-3 ms/C emitted |
|---|---:|---:|---:|---:|---:|---:|
| A revised 4 | 18.402 | 2.102 | 0.650 | 0.650 | 2.500 | 12.500 |
| A revised 6 | 27.706 | 4.806 | 1.000 | 0.900 | 6.000 | 15.000 |
| A revised 8 | 50.886 | 16.608 | 1.400 | 1.100 | 14.000 | 17.778 |
| B warm 4 | 33.025 | 9.791 | 2.000 | 0.900 | 7.000 | 13.333 |
| B warm 6 | 46.407 | 14.607 | 2.700 | 1.100 | 12.000 | 16.000 |
| B warm 8 | 60.064 | 19.540 | 3.400 | 1.300 | 17.000 | 18.824 |

Allocate modest W3/W4 savings versus the attention+YaRN/GDN budgets and query/snapshot traffic; W5 removes duplicate backbone streams, split/host route effects on GPU work and keeps R>8 expert weighting grouped. C6 was not profiled; its numbers are engineering allocations within adjacent C shapes, not interpolated measurements. W2 is the *remaining* wall reduction; its large C8/B burden requires elimination of the observed dual-path launches and heavy host gaps, not just tuning suffix acceptance. If a counterfactual misses its budget, make up the observed gap in another exclusive category and still meet all final rates/quality; the pass line never moves to a weaker baseline or warmed cold fixture.

**Admission wall milliseconds to recover [INFERENCE]** — Stage 1 exact JSON rounded to nearest ms. Wave 1 owns the full admission budget: one pass under `max_read`, co-reads not lost, eliminate warm copies/trim stalls and overlap staging at piece granularity. Later waves may not mask missed admission by reclassifying prompt work as decode or vice versa.

| Workload | Stage-1 C4/6/8 admission ms | W1 required savings ms (C4/6/8) | Stage-3 C4/6/8 caps ms |
|---|---:|---:|---:|
| A revised | 8471 / 12351 / 20427 | 971 / 1351 / 5427 | 7500 / 11000 / 15000 |
| B warm | 13631 / 19828 / 24521 | 12131 / 17828 / 22021 | 1500 / 2000 / 2500 |
| B cold | 82311 / 137673 / 193240 | 46311 / 83673 / 121240 | 36000 / 54000 / 72000 |

## Verbatim Stage-1 appendix

The remainder preserves the source's labels (including the now-falsified step-**candidate** convention) and every phase-specific top 20; use the corrected audit above when interpreting them.

## Revised Tier A prompt
Revised Tier A runs replace zero-based slot 2 only with the disjoint pure original chapter-28 excerpt `A-3-revised.txt` / `.ids`. Its exact source offsets, hash, 4096-token count and 8-gram uniqueness are in `A-3-revised.json`. Other slots are unchanged. Revised copy and nocopy runs use the same set. Original prompt and all original results remain in place.


## QA revision: duration and occupancy
For nonprofiled runs ms/BGEN-step is null: unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps (Steward T-202). Profiled values are phase wall / (norm dispatch count / 80); the candidate is not independently validated. Full-C wall runs from last BADM to first BDONE and may contain some final-step scheduling after a stream emitted its last token; it is not proof every step had C active. Early stop means the run did not sustain the requested generation budget across all streams. Original all4 Tier A early-EOS runs and profiles remain archived below; do not compare their mixed-occupancy rates as full-C 512.

| run | offered | early finish slot: generated/finish | full-C wall s | candidate ms/step | denominator |
|---|---:|---|---:|---:|---|
| A-all4-c4-baseline | 4 | {'2': {'generated': 68, 'finish': 'stop'}} | 1.757676544 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-all4-c4-profile | 4 | {'2': {'generated': 68, 'finish': 'stop'}} | 1.931163675 | 24.496806626966293 | native_add_rms_norm_q8_1_kernel<512> calls / 80; phase-clipped estimate, requires validation |
| A-all4-c4-queued | 8 | {'2': {'generated': 68, 'finish': 'stop'}, '4': {'generated': 122, 'finish': 'stop'}} | None | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-all4-c4-revised | 4 | {} | 8.349746674 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-all4-c4-revisedprofile | 4 | {} | 9.180614252 | 27.398745022471907 | native_add_rms_norm_q8_1_kernel<512> calls / 80; phase-clipped estimate, requires validation |
| A-all4-c4-revisedqueued | 8 | {'4': {'generated': 122, 'finish': 'stop'}} | None | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-all4-c6-baseline | 6 | {'2': {'generated': 68, 'finish': 'stop'}} | 2.540684354 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-all4-c6-revised | 6 | {} | 12.707750104 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-all4-c8-baseline | 8 | {'2': {'generated': 111, 'finish': 'stop'}} | 8.104394833 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-all4-c8-nocopy | 8 | {'4': {'generated': 307, 'finish': 'stop'}} | 10.31972626 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-all4-c8-profile | 8 | {'2': {'generated': 111, 'finish': 'stop'}} | 8.885702682 | 38.98006164952639 | native_add_rms_norm_q8_1_kernel<512> calls / 80; phase-clipped estimate, requires validation |
| A-all4-c8-revised | 8 | {} | 22.345109144 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-all4-c8-revisednocopy | 8 | {'4': {'generated': 307, 'finish': 'stop'}} | 10.280935931 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-all4-c8-revisedprofile | 8 | {} | 25.767411996 | 39.15901489414695 | native_add_rms_norm_q8_1_kernel<512> calls / 80; phase-clipped estimate, requires validation |
| A-q8-c4-baseline | 4 | {} | 15.301095674 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-q8-c4-revised | 4 | {} | 14.829674867 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-q8-c6-baseline | 6 | {} | 19.86220092 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-q8-c6-revised | 6 | {} | 19.384671388 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-q8-c8-baseline | 8 | {'4': {'generated': 475, 'finish': 'stop'}} | 25.309070142 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-q8-c8-revised | 8 | {} | 29.47689692 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-turbo-c4-baseline | 4 | {} | 17.632216035 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-turbo-c4-revised | 4 | {} | 17.835130307 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-turbo-c6-baseline | 6 | {} | 21.537762574 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-turbo-c6-revised | 6 | {'3': {'generated': 327, 'finish': 'stop'}} | 17.96268742 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-turbo-c8-baseline | 8 | {} | 27.466513974 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| A-turbo-c8-revised | 8 | {} | 28.414718873 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-all4-c4-baseline | 4 | {} | 0 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-all4-c4-preload | 4 | {} | 6.918671339 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-all4-c4-preloadprofile | 4 | {} | 8.563451637 | 28.18612041265823 | native_add_rms_norm_q8_1_kernel<512> calls / 80; phase-clipped estimate, requires validation |
| B-all4-c4-queued | 8 | {} | None | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-all4-c6-baseline | 6 | {} | 0 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-all4-c6-preload | 6 | {} | 9.482402413 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-all4-c8-baseline | 8 | {} | 0 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-all4-c8-nocopy | 8 | {} | 0 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-all4-c8-preload | 8 | {} | 12.403218163 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-all4-c8-preloadnocopy | 8 | {} | 12.476939801 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-all4-c8-preloadprofile | 8 | {} | 14.262999626 | 44.18865729753915 | native_add_rms_norm_q8_1_kernel<512> calls / 80; phase-clipped estimate, requires validation |
| B-q8-c4-baseline | 4 | {} | 0 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-q8-c4-preload | 4 | {} | 8.672594536 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-q8-c6-baseline | 6 | {} | 0 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-q8-c6-preload | 6 | {} | 13.836533573 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-q8-c8-baseline | 8 | {'7': {'generated': 250, 'finish': 'stop'}} | 0 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-q8-c8-preload | 8 | {'3': {'generated': 73, 'finish': 'stop'}} | 8.250408203 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-turbo-c4-baseline | 4 | {} | 0 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-turbo-c4-preload | 4 | {} | 16.634157673 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-turbo-c6-baseline | 6 | {} | 0 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-turbo-c6-preload | 6 | {} | 18.299437371 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-turbo-c8-baseline | 8 | {} | 0 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |
| B-turbo-c8-preload | 8 | {} | 24.448457942 | None | unavailable read-only without rocprofv3: unmodified stdout omits zero-offer scheduler steps |

## Copy verifier active histogram
Counts cover only speculative steps with at least one pair, not all scheduler steps; absence does not prove a lack of concurrency. Protocol BADM/BDONE ordering is authoritative.

| run | active: trace count | first finish before final admission? | preload s |
|---|---|---|---:|
| A-all4-c4-baseline | {'1': 33, '2': 4, '3': 221, '4': 42} | False | - |
| A-all4-c4-profile | {'1': 33, '2': 4, '3': 221, '4': 42} | False | - |
| A-all4-c4-queued | {'1': 23, '2': 74, '3': 241, '4': 281} | True | - |
| A-all4-c4-revised | {'1': 33, '3': 4, '4': 265} | False | - |
| A-all4-c4-revisedprofile | {'1': 33, '3': 4, '4': 265} | False | - |
| A-all4-c4-revisedqueued | {'1': 2, '2': 18, '3': 330, '4': 288} | True | - |
| A-all4-c6-baseline | {'1': 29, '2': 13, '3': 3, '4': 5, '5': 221, '6': 49} | False | - |
| A-all4-c6-revised | {'1': 29, '2': 13, '4': 3, '5': 5, '6': 272} | False | - |
| A-all4-c8-baseline | {'1': 28, '2': 37, '3': 1, '4': 10, '5': 11, '6': 5, '7': 230, '8': 66} | False | - |
| A-all4-c8-nocopy | {} | False | - |
| A-all4-c8-profile | {'1': 28, '2': 37, '3': 1, '4': 10, '5': 11, '6': 5, '7': 230, '8': 66} | False | - |
| A-all4-c8-revised | {'1': 12, '2': 46, '3': 17, '4': 3, '5': 6, '6': 9, '7': 16, '8': 295} | False | - |
| A-all4-c8-revisednocopy | {} | False | - |
| A-all4-c8-revisedprofile | {'1': 12, '2': 46, '3': 17, '4': 3, '5': 6, '6': 9, '7': 16, '8': 295} | False | - |
| A-q8-c4-baseline | {'1': 28, '2': 6, '3': 2, '4': 280} | False | - |
| A-q8-c4-revised | {'1': 11, '2': 54, '3': 24, '4': 281} | False | - |
| A-q8-c6-baseline | {'1': 4, '2': 8, '3': 18, '4': 1, '5': 34, '6': 272} | False | - |
| A-q8-c6-revised | {'1': 2, '2': 18, '3': 15, '4': 17, '5': 21, '6': 273} | False | - |
| A-q8-c8-baseline | {'1': 2, '3': 24, '4': 3, '5': 8, '6': 9, '7': 3, '8': 269} | False | - |
| A-q8-c8-revised | {'1': 3, '2': 11, '3': 27, '4': 7, '5': 27, '6': 9, '7': 29, '8': 283} | False | - |
| A-turbo-c4-baseline | {'1': 9, '2': 14, '3': 4, '4': 260} | False | - |
| A-turbo-c4-revised | {'1': 2, '2': 5, '3': 18, '4': 259} | False | - |
| A-turbo-c6-baseline | {'1': 9, '2': 48, '3': 13, '4': 1, '5': 32, '6': 262} | False | - |
| A-turbo-c6-revised | {'1': 18, '2': 33, '3': 6, '4': 7, '5': 70, '6': 210} | False | - |
| A-turbo-c8-baseline | {'1': 1, '2': 29, '3': 5, '4': 44, '5': 6, '6': 2, '7': 29, '8': 267} | False | - |
| A-turbo-c8-revised | {'1': 27, '2': 48, '3': 4, '4': 1, '5': 6, '6': 1, '7': 4, '8': 274} | False | - |
| B-all4-c4-baseline | {'1': 265} | True | - |
| B-all4-c4-preload | {'1': 1, '2': 14, '3': 16, '4': 140} | False | 36.673350941 |
| B-all4-c4-preloadprofile | {'1': 1, '2': 14, '3': 16, '4': 140} | False | 37.674569359 |
| B-all4-c4-queued | {'1': 598} | True | - |
| B-all4-c6-baseline | {'1': 452} | True | - |
| B-all4-c6-preload | {'1': 5, '2': 19, '3': 3, '4': 11, '5': 15, '6': 143} | False | 70.062634936 |
| B-all4-c8-baseline | {'1': 720, '2': 1} | True | - |
| B-all4-c8-nocopy | {} | True | - |
| B-all4-c8-preload | {'1': 1, '2': 2, '3': 9, '4': 1, '5': 10, '6': 13, '7': 4, '8': 150} | False | 99.326998812 |
| B-all4-c8-preloadnocopy | {} | False | 87.91775479 |
| B-all4-c8-preloadprofile | {'1': 1, '2': 2, '3': 9, '4': 1, '5': 10, '6': 13, '7': 4, '8': 150} | False | 101.173998979 |
| B-q8-c4-baseline | {'1': 377} | True | - |
| B-q8-c4-preload | {'1': 10, '2': 8, '3': 2, '4': 145} | False | 61.883459281 |
| B-q8-c6-baseline | {'1': 444, '2': 18} | True | - |
| B-q8-c6-preload | {'1': 8, '2': 13, '3': 15, '4': 2, '5': 2, '6': 153} | False | 96.338728945 |
| B-q8-c8-baseline | {'1': 679} | True | - |
| B-q8-c8-preload | {'1': 16, '2': 2, '3': 29, '4': 5, '5': 2, '6': 5, '7': 101, '8': 50} | False | 124.768002353 |
| B-turbo-c4-baseline | {'1': 174, '2': 82} | True | - |
| B-turbo-c4-preload | {'1': 2, '2': 1, '4': 105} | False | 58.111335211 |
| B-turbo-c6-baseline | {'1': 298, '2': 99} | True | - |
| B-turbo-c6-preload | {'2': 4, '3': 20, '4': 12, '5': 14, '6': 139} | False | 85.609048302 |
| B-turbo-c8-baseline | {'1': 485, '2': 145} | True | - |
| B-turbo-c8-preload | {'1': 1, '3': 5, '4': 6, '5': 19, '6': 7, '7': 4, '8': 161} | False | 114.837398455 |

Tier B default framing can serialize long admissions: upstream `main.cpp:1581-1590` admits BCO only when total co-read fits `engine.max_read()`; `main.cpp:1208-1233` runs active decode between prefill pieces. See BADM/BDONE in raw stdout. Runs with no simultaneous slots are nonqualifying; post-last-admission rates are not aggregate concurrent decode.

## rocprofv3 profiles
Detailed top-20, wall/GPU union and tentative category ledger: `A-all4-c4-profile/kernel-ledger.md` and `A-all4-c8-profile/kernel-ledger.md`. Kernel-name categories are incomplete and overlapping workloads cannot be rigorously attributed by names alone. Step denominators are candidate fused-norm dispatch count / 80, not independently validated. Profile totals and per-step candidate results cannot justify exact roofline targets.

Per-stream timing and complete evidence are in `summary.json` and each run directory. The kernel trace does not provide complete allocation accounting or unambiguous per-category attribution; do not treat candidate per-step values as exact roofline bounds.

## Profiling ledgers
The following are directly derived from the trace, with candidate denominator and category limitations retained.


# A-all4-c4-profile kernel ledger

Phase boundaries are host-monotonic first preload (when present) or send to last BADM and last BADM to last BDONE; startup/teardown excluded. Device kernel intervals crossing phase boundaries are excluded. Summed GPU time can exceed wall due to overlapping queues. Host residual is wall minus interval union; includes waits, copies, scheduling, launch overhead and is not pure CPU compute.

## prefill
Wall 8972.247 ms; GPU kernel sum 7145.861 ms; GPU kernel union 7145.861 ms; wall minus union 1826.385 ms; 49984 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::i8m_kernel<8, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 30.4117 | 4960 | 438.1413 | 2173.1811 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 15.8320 | 1664 | 679.8870 | 1131.3319 |
| void herd::leapquant::(anonymous namespace)::leap_wy_state<true>(float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk const*, float*, float*, int, int, int) | 8.1286 | 1800 | 322.7003 | 580.8606 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 6.3352 | 832 | 544.1195 | 452.7074 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 5.7307 | 640 | 639.8583 | 409.5093 |
| Cijk_Alik_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 4.9028 | 1365 | 256.6628 | 350.3447 |
| Cijk_Ailk_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 4.2070 | 1297 | 231.7871 | 300.6278 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 4, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 3.4212 | 288 | 848.8641 | 244.4729 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<32, 64, 4, 4>(float const*, float const*, float*, int, int, int) | 2.0289 | 640 | 226.5390 | 144.9849 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.9642 | 320 | 438.6298 | 140.3615 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.7648 | 144 | 875.7893 | 126.1137 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 1.3438 | 1440 | 66.6839 | 96.0249 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<16, 64, 2, 4>(float const*, float const*, float*, int, int, int) | 1.1522 | 640 | 128.6430 | 82.3315 |
| strata::poly::(anonymous namespace)::moe_sum_kernel(float const*, float const*, float*, int, int) | 1.0211 | 720 | 101.3459 | 72.9690 |
| strata::kernels::(anonymous namespace)::i8m_quantize4_kernel(float const*, int const*, long long, int, long long, unsigned int*, float*, float*) | 0.9859 | 5664 | 12.4382 | 70.4502 |
| herd::leapquant::(anonymous namespace)::leap_wy_coefficients(float const*, float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk*, int, int, int) | 0.9297 | 1920 | 34.6009 | 66.4337 |
| strata::poly::(anonymous namespace)::conv4_silu_rows_kernel(float const*, float const*, float const*, float*, int) | 0.8559 | 480 | 127.4159 | 61.1596 |
| herd::turbo3::(anonymous namespace)::ov_softmax_block_f32(float*, int, int, long, long, int, int, int, int, long, float*, float*, float*, bool, int const*, int const*, int, bool, __half*, int const*) | 0.8455 | 1365 | 44.2607 | 60.4159 |
| herd::leapquant::(anonymous namespace)::leap_upgrade_from_fp32_kernel(float const*, float*, int) | 0.7253 | 480 | 107.9746 | 51.8278 |
| strata::poly::(anonymous namespace)::swiglu_clamp_i8_rows_kernel(float const*, unsigned int*, float*, float*, int, float, strata::poly::ExpertScales) | 0.7162 | 640 | 79.9632 | 51.1764 |

## decode
Wall 10901.079 ms; GPU kernel sum 7269.340 ms; GPU kernel union 7269.340 ms; wall minus union 3631.739 ms; 531258 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<18, strata::kernels::MmvqIds>(strata::kernels::MmvqIds, unsigned long, int, int) | 20.3224 | 23140 | 63.8421 | 1477.3059 |
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<21, strata::kernels::MmvqIds>(strata::kernels::MmvqIds, unsigned long, int, int) | 8.4358 | 8900 | 68.9023 | 613.2303 |
| void strata::kernels::(anonymous namespace)::native_small_mmvq_kernel<strata::kernels::(anonymous namespace)::Q80Block, 8, false>(strata::kernels::(anonymous namespace)::Q80Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int) | 8.4102 | 34959 | 17.4880 | 611.3625 |
| herd::leapquant::(anonymous namespace)::leap_gdn_state_seqs_kernel(float const*, float const*, float const*, herd::leapquant::SeqBatch, float*, int, int, int, int) | 7.1238 | 13350 | 38.7905 | 517.8526 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 5, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 7.0517 | 14833 | 34.5588 | 512.6102 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 5, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 5.5721 | 17930 | 22.5907 | 405.0517 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny<false>(float const*, unsigned char const*, unsigned short const*, unsigned char const*, unsigned short const*, float*, int, long, long long const*, int, int, float, int, int) | 5.2515 | 16420 | 23.2492 | 381.7512 |
| void strata::kernels::(anonymous namespace)::native_mmvq_slots_kernel<strata::kernels::(anonymous namespace)::Q2KTraits, 1, strata::kernels::MmvqIds>(strata::kernels::MmvqIds, int, int) | 3.9561 | 3560 | 80.7822 | 287.5845 |
| void strata::poly::(anonymous namespace)::gemv_rows_kernel<float>(float const*, float const*, float const*, float*, float*, int, int, int, int) | 3.7480 | 25280 | 10.7775 | 272.4544 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 6, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 2.8175 | 5551 | 36.8967 | 204.8138 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 6, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 2.2660 | 6710 | 24.5487 | 164.7219 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 2.1923 | 35600 | 4.4766 | 159.3654 |
| void strata::poly::(anonymous namespace)::head_norm_rope_kernel<true>(float const*, int, float const*, float*, int, int, int, float, float const*, long long, float, int const*, int, long long const*, int, strata::poly::RopeYarn) | 1.9183 | 32840 | 4.2462 | 139.4448 |
| void strata::poly::(anonymous namespace)::route_kernel<8>(float const*, int, int, int, int, float, float const*, float const*, bool, float, int*, float*) | 1.8447 | 17800 | 7.5337 | 134.1004 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 4, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.7048 | 3822 | 32.4248 | 123.9277 |
| strata::kernels::(anonymous namespace)::native_quantize_q8_1_kernel(float const*, strata::kernels::(anonymous namespace)::Q81Block*, int) | 1.4325 | 53845 | 1.9339 | 104.1330 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 4, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.3392 | 4620 | 21.0715 | 97.3503 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 2, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.2821 | 3094 | 30.1221 | 93.1977 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny_merge<4>(float const*, float*, int, int) | 1.1746 | 16420 | 5.2003 | 85.3891 |
| herd::saw4::(anonymous namespace)::encode_rows_kernel(float const*, herd::saw4::RowCaches, int, int, long long const*) | 1.1560 | 8900 | 9.4420 | 84.0334 |
Candidate BGEN steps: 445; native_add_rms_norm_q8_1_kernel<512> dispatches 35600 / 80. Phase boundary can include admission/retirement dispatches; not independently verified as exact.

| Identifiable kernel category | total ms | ms/candidate step |
|---|---:|---:|
| MoE identifiable | 2641.3558 | 5.9356 |
| Unattributed/shared | 3280.4087 | 7.3717 |
| GDN/snapshot identifiable | 656.9566 | 1.4763 |
| Attention identifiable | 551.1737 | 1.2386 |
| YaRN/head norm combined | 139.4448 | 0.3134 |
| Wall minus GPU union (not pure host) | 3631.7393 | 8.1612 |
| Total wall | 10901.0789 | 24.4968 |


# A-all4-c4-revisedprofile kernel ledger

Phase boundaries are host-monotonic first preload (when present) or send to last BADM and last BADM to last BDONE; startup/teardown excluded. Device kernel intervals crossing phase boundaries are excluded. Summed GPU time can exceed wall due to overlapping queues. Host residual is wall minus interval union; includes waits, copies, scheduling, launch overhead and is not pure CPU compute.

## prefill
Wall 8870.775 ms; GPU kernel sum 7048.527 ms; GPU kernel union 7048.527 ms; wall minus union 1822.249 ms; 49999 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::i8m_kernel<8, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 30.3754 | 4960 | 431.6567 | 2141.0170 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 15.8388 | 1664 | 670.9155 | 1116.4034 |
| void herd::leapquant::(anonymous namespace)::leap_wy_state<true>(float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk const*, float*, float*, int, int, int) | 8.1261 | 1800 | 318.2039 | 572.7671 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 6.3153 | 832 | 535.0163 | 445.1336 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 5.7204 | 640 | 630.0112 | 403.2072 |
| Cijk_Alik_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 4.9001 | 1367 | 252.6577 | 345.3830 |
| Cijk_Ailk_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 4.2094 | 1298 | 228.5810 | 296.6981 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 4, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 3.4271 | 288 | 838.7597 | 241.5628 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<32, 64, 4, 4>(float const*, float const*, float*, int, int, int) | 2.0278 | 640 | 223.3262 | 142.9287 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.9496 | 320 | 429.4307 | 137.4178 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.7703 | 144 | 866.5490 | 124.7831 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 1.3476 | 1440 | 65.9603 | 94.9829 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<16, 64, 2, 4>(float const*, float const*, float*, int, int, int) | 1.1509 | 640 | 126.7554 | 81.1235 |
| strata::poly::(anonymous namespace)::moe_sum_kernel(float const*, float const*, float*, int, int) | 1.0319 | 720 | 101.0199 | 72.7343 |
| strata::kernels::(anonymous namespace)::i8m_quantize4_kernel(float const*, int const*, long long, int, long long, unsigned int*, float*, float*) | 0.9942 | 5664 | 12.3724 | 70.0774 |
| herd::leapquant::(anonymous namespace)::leap_wy_coefficients(float const*, float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk*, int, int, int) | 0.9294 | 1920 | 34.1203 | 65.5111 |
| strata::poly::(anonymous namespace)::conv4_silu_rows_kernel(float const*, float const*, float const*, float*, int) | 0.8762 | 480 | 128.6714 | 61.7623 |
| herd::turbo3::(anonymous namespace)::ov_softmax_block_f32(float*, int, int, long, long, int, int, int, int, long, float*, float*, float*, bool, int const*, int const*, int, bool, __half*, int const*) | 0.8492 | 1367 | 43.7847 | 59.8536 |
| herd::leapquant::(anonymous namespace)::leap_upgrade_from_fp32_kernel(float const*, float*, int) | 0.7241 | 480 | 106.3369 | 51.0417 |
| strata::poly::(anonymous namespace)::swiglu_clamp_i8_rows_kernel(float const*, unsigned int*, float*, float*, int, float, strata::poly::ExpertScales) | 0.7181 | 640 | 79.0859 | 50.6150 |

## decode
Wall 12192.442 ms; GPU kernel sum 8413.782 ms; GPU kernel union 8413.782 ms; wall minus union 3778.659 ms; 547390 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<18, strata::kernels::MmvqIds>(strata::kernels::MmvqIds, unsigned long, int, int) | 21.9788 | 23140 | 79.9157 | 1849.2503 |
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<21, strata::kernels::MmvqIds>(strata::kernels::MmvqIds, unsigned long, int, int) | 9.1379 | 8900 | 86.3871 | 768.8455 |
| herd::leapquant::(anonymous namespace)::leap_gdn_state_seqs_kernel(float const*, float const*, float const*, herd::leapquant::SeqBatch, float*, int, int, int, int) | 7.2018 | 13350 | 45.3889 | 605.9417 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 7, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 6.8985 | 14469 | 40.1148 | 580.4214 |
| void strata::kernels::(anonymous namespace)::native_small_mmvq_kernel<strata::kernels::(anonymous namespace)::Q80Block, 8, false>(strata::kernels::(anonymous namespace)::Q80Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int) | 6.0847 | 29268 | 17.4919 | 511.9528 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny<false>(float const*, unsigned char const*, unsigned short const*, unsigned char const*, unsigned short const*, float*, int, long, long long const*, int, int, float, int, int) | 5.7158 | 20920 | 22.9883 | 480.9145 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 7, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 5.5575 | 17490 | 26.7350 | 467.5958 |
| void strata::kernels::(anonymous namespace)::native_mmvq_slots_kernel<strata::kernels::(anonymous namespace)::Q2KTraits, 1, strata::kernels::MmvqIds>(strata::kernels::MmvqIds, int, int) | 4.3069 | 3560 | 101.7900 | 362.3723 |
| void strata::poly::(anonymous namespace)::gemv_rows_kernel<float>(float const*, float const*, float const*, float*, float*, int, int, int, int) | 3.8823 | 26960 | 12.1161 | 326.6513 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 6, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 2.1445 | 4914 | 36.7188 | 180.4364 |
| void strata::poly::(anonymous namespace)::head_norm_rope_kernel<true>(float const*, int, float const*, float*, int, int, int, float, float const*, long long, float, int const*, int, long long const*, int, strata::poly::RopeYarn) | 2.0582 | 41840 | 4.1389 | 173.1702 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 1.8860 | 35600 | 4.4575 | 158.6869 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 2, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.7507 | 4914 | 29.9761 | 147.3027 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 6, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.7219 | 5940 | 24.3894 | 144.8728 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 8, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.7185 | 3276 | 44.1357 | 144.5885 |
| void strata::poly::(anonymous namespace)::route_kernel<8>(float const*, int, int, int, int, float, float const*, float const*, bool, float, int*, float*) | 1.5996 | 17800 | 7.5610 | 134.5864 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 2, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.4112 | 5940 | 19.9893 | 118.7364 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 8, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.4055 | 3960 | 29.8628 | 118.2567 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny_merge<4>(float const*, float*, int, int) | 1.3032 | 20920 | 5.2411 | 109.6443 |
| strata::kernels::(anonymous namespace)::native_quantize_q8_1_kernel(float const*, strata::kernels::(anonymous namespace)::Q81Block*, int) | 1.2516 | 53845 | 1.9558 | 105.3086 |
Candidate BGEN steps: 445; native_add_rms_norm_q8_1_kernel<512> dispatches 35600 / 80. Phase boundary can include admission/retirement dispatches; not independently verified as exact.

| Identifiable kernel category | total ms | ms/candidate step |
|---|---:|---:|
| MoE identifiable | 3263.4478 | 7.3336 |
| GDN/snapshot identifiable | 748.3931 | 1.6818 |
| Unattributed/shared | 3552.8680 | 7.9840 |
| Attention identifiable | 675.9029 | 1.5189 |
| YaRN/head norm combined | 173.1702 | 0.3891 |
| Wall minus GPU union (not pure host) | 3778.6595 | 8.4914 |
| Total wall | 12192.4415 | 27.3987 |


# A-all4-c8-profile kernel ledger

Phase boundaries are host-monotonic first preload (when present) or send to last BADM and last BADM to last BDONE; startup/teardown excluded. Device kernel intervals crossing phase boundaries are excluded. Summed GPU time can exceed wall due to overlapping queues. Host residual is wall minus interval union; includes waits, copies, scheduling, launch overhead and is not pure CPU compute.

## prefill
Wall 21253.476 ms; GPU kernel sum 14338.132 ms; GPU kernel union 14338.128 ms; wall minus union 6915.348 ms; 98972 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::i8m_kernel<8, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 30.4074 | 9920 | 439.5009 | 4359.8484 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 15.8179 | 3328 | 681.4897 | 2267.9976 |
| void herd::leapquant::(anonymous namespace)::leap_wy_state<true>(float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk const*, float*, float*, int, int, int) | 8.1301 | 3600 | 323.8068 | 1165.7043 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 6.3080 | 1664 | 543.5425 | 904.4547 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 5.9726 | 1344 | 637.1767 | 856.3655 |
| Cijk_Alik_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 4.9119 | 2761 | 255.0807 | 704.2778 |
| Cijk_Ailk_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 4.1992 | 2606 | 231.0393 | 602.0884 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 4, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 3.4239 | 576 | 852.3059 | 490.9282 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<32, 64, 4, 4>(float const*, float const*, float*, int, int, int) | 2.0267 | 1280 | 227.0276 | 290.5953 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.8009 | 640 | 403.4688 | 258.2201 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.7626 | 288 | 877.5073 | 252.7221 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 1.3422 | 2800 | 68.7292 | 192.4418 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<16, 64, 2, 4>(float const*, float const*, float*, int, int, int) | 1.1518 | 1280 | 129.0169 | 165.1416 |
| strata::poly::(anonymous namespace)::moe_sum_kernel(float const*, float const*, float*, int, int) | 1.0194 | 1280 | 114.1850 | 146.1568 |
| strata::kernels::(anonymous namespace)::i8m_quantize4_kernel(float const*, int const*, long long, int, long long, unsigned int*, float*, float*) | 0.9844 | 11328 | 12.4596 | 141.1422 |
| herd::leapquant::(anonymous namespace)::leap_wy_coefficients(float const*, float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk*, int, int, int) | 0.9287 | 3840 | 34.6770 | 133.1597 |
| strata::poly::(anonymous namespace)::conv4_silu_rows_kernel(float const*, float const*, float const*, float*, int) | 0.8569 | 960 | 127.9785 | 122.8593 |
| herd::turbo3::(anonymous namespace)::ov_softmax_block_f32(float*, int, int, long, long, int, int, int, int, long, float*, float*, float*, bool, int const*, int const*, int, bool, __half*, int const*) | 0.8459 | 2761 | 43.9283 | 121.2860 |
| herd::leapquant::(anonymous namespace)::leap_upgrade_from_fp32_kernel(float const*, float*, int) | 0.7258 | 960 | 108.3977 | 104.0618 |
| strata::poly::(anonymous namespace)::swiglu_clamp_i8_rows_kernel(float const*, unsigned int*, float*, float*, int, float, strata::poly::ExpertScales) | 0.7153 | 1312 | 78.1709 | 102.5603 |

## decode
Wall 28806.266 ms; GPU kernel sum 14598.973 ms; GPU kernel union 14598.973 ms; wall minus union 14207.293 ms; 991420 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<18, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, unsigned long, int, int) | 23.1815 | 68120 | 49.6810 | 3384.2665 |
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<21, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, unsigned long, int, int) | 9.8016 | 26198 | 54.6201 | 1430.9378 |
| herd::leapquant::(anonymous namespace)::leap_gdn_state_seqs_kernel(float const*, float const*, float const*, herd::leapquant::SeqBatch, float*, int, int, int, int) | 7.5471 | 22170 | 49.6975 | 1101.7944 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny<false>(float const*, unsigned char const*, unsigned short const*, unsigned char const*, unsigned short const*, float*, int, long, long long const*, int, int, float, int, int) | 6.0172 | 38320 | 22.9240 | 878.4466 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 6, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 4.9428 | 21112 | 34.1793 | 721.5938 |
| void strata::kernels::(anonymous namespace)::native_mmvq_slots_kernel<strata::kernels::(anonymous namespace)::Q2KTraits, 1, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, int, int) | 4.7971 | 10480 | 66.8248 | 700.3242 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 5, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 4.6174 | 21931 | 30.7367 | 674.0867 |
| void strata::poly::(anonymous namespace)::gemv_rows_kernel<float>(float const*, float const*, float const*, float*, float*, int, int, int, int) | 4.4458 | 58880 | 11.0232 | 649.0461 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 6, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 3.9981 | 25520 | 22.8716 | 583.6840 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 5, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 3.6805 | 26510 | 20.2684 | 537.3161 |
| strata::poly::(anonymous namespace)::add_scaled_kernel(strata::poly::ScaledRows, int, int) | 2.9037 | 52400 | 8.0898 | 423.9077 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 7, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 2.2948 | 8463 | 39.5865 | 335.0209 |
| void strata::poly::(anonymous namespace)::head_norm_rope_kernel<true>(float const*, int, float const*, float*, int, int, int, float, float const*, long long, float, int const*, int, long long const*, int, strata::poly::RopeYarn) | 2.0838 | 76640 | 3.9694 | 304.2115 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 7, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.8676 | 10230 | 26.6519 | 272.6490 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 1.8168 | 59120 | 4.4864 | 265.2353 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 4, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.4517 | 7280 | 29.1118 | 211.9342 |
| strata::kernels::(anonymous namespace)::native_quantize_q8_1_kernel(float const*, strata::kernels::(anonymous namespace)::Q81Block*, int) | 1.4404 | 112259 | 1.8733 | 210.2906 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny_merge<4>(float const*, float*, int, int) | 1.3392 | 38320 | 5.1021 | 195.5111 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 4, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.1442 | 8800 | 18.9826 | 167.0470 |
| strata::poly::(anonymous namespace)::copy2_kernel(unsigned int const*, unsigned int*, int, unsigned int const*, unsigned int*, int) | 1.0360 | 30368 | 4.9802 | 151.2400 |
Candidate BGEN steps: 739; native_add_rms_norm_q8_1_kernel<512> dispatches 59120 / 80. Phase boundary can include admission/retirement dispatches; not independently verified as exact.

| Identifiable kernel category | total ms | ms/candidate step |
|---|---:|---:|
| MoE identifiable | 5690.1624 | 7.6998 |
| GDN/snapshot identifiable | 1335.4167 | 1.8071 |
| Attention identifiable | 1211.7117 | 1.6397 |
| Unattributed/shared | 6057.4706 | 8.1968 |
| YaRN/head norm combined | 304.2115 | 0.4117 |
| Wall minus GPU union (not pure host) | 14207.2928 | 19.2250 |
| Total wall | 28806.2656 | 38.9801 |


# A-all4-c8-revisedprofile kernel ledger

Phase boundaries are host-monotonic first preload (when present) or send to last BADM and last BADM to last BDONE; startup/teardown excluded. Device kernel intervals crossing phase boundaries are excluded. Summed GPU time can exceed wall due to overlapping queues. Host residual is wall minus interval union; includes waits, copies, scheduling, launch overhead and is not pure CPU compute.

## prefill
Wall 21027.946 ms; GPU kernel sum 14208.233 ms; GPU kernel union 14208.229 ms; wall minus union 6819.717 ms; 98987 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::i8m_kernel<8, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 30.3956 | 9920 | 435.3511 | 4318.6826 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 15.8075 | 3328 | 674.8715 | 2245.9724 |
| void herd::leapquant::(anonymous namespace)::leap_wy_state<true>(float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk const*, float*, float*, int, int, int) | 8.1282 | 3600 | 320.7986 | 1154.8750 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 6.2914 | 1664 | 537.1989 | 893.8990 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 5.9848 | 1344 | 632.6873 | 850.3317 |
| Cijk_Alik_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 4.9036 | 2763 | 252.1602 | 696.7187 |
| Cijk_Ailk_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 4.1967 | 2607 | 228.7217 | 596.2775 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 4, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 3.4275 | 576 | 845.4599 | 486.9849 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<32, 64, 4, 4>(float const*, float const*, float*, int, int, int) | 2.0286 | 1280 | 225.1816 | 288.2324 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.7941 | 640 | 398.2868 | 254.9036 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.7641 | 288 | 870.2909 | 250.6438 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 1.3434 | 2800 | 68.1711 | 190.8792 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<16, 64, 2, 4>(float const*, float const*, float*, int, int, int) | 1.1518 | 1280 | 127.8519 | 163.6505 |
| strata::poly::(anonymous namespace)::moe_sum_kernel(float const*, float const*, float*, int, int) | 1.0253 | 1280 | 113.8049 | 145.6702 |
| strata::kernels::(anonymous namespace)::i8m_quantize4_kernel(float const*, int const*, long long, int, long long, unsigned int*, float*, float*) | 0.9913 | 11328 | 12.4340 | 140.8523 |
| herd::leapquant::(anonymous namespace)::leap_wy_coefficients(float const*, float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk*, int, int, int) | 0.9290 | 3840 | 34.3736 | 131.9946 |
| strata::poly::(anonymous namespace)::conv4_silu_rows_kernel(float const*, float const*, float const*, float*, int) | 0.8725 | 960 | 129.1295 | 123.9643 |
| herd::turbo3::(anonymous namespace)::ov_softmax_block_f32(float*, int, int, long, long, int, int, int, int, long, float*, float*, float*, bool, int const*, int const*, int, bool, __half*, int const*) | 0.8481 | 2763 | 43.6122 | 120.5004 |
| herd::leapquant::(anonymous namespace)::leap_upgrade_from_fp32_kernel(float const*, float*, int) | 0.7252 | 960 | 107.3320 | 103.0387 |
| strata::poly::(anonymous namespace)::swiglu_clamp_i8_rows_kernel(float const*, unsigned int*, float*, float*, int, float, strata::poly::ExpertScales) | 0.7159 | 1312 | 77.5251 | 101.7129 |

## decode
Wall 31444.689 ms; GPU kernel sum 16103.252 ms; GPU kernel union 16103.252 ms; wall minus union 15341.437 ms; 1078813 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<18, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, unsigned long, int, int) | 23.3035 | 73632 | 50.9646 | 3752.6260 |
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<21, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, unsigned long, int, int) | 9.8784 | 28318 | 56.1744 | 1590.7470 |
| herd::leapquant::(anonymous namespace)::leap_gdn_state_seqs_kernel(float const*, float const*, float const*, herd::leapquant::SeqBatch, float*, int, int, int, int) | 7.6435 | 24090 | 51.0936 | 1230.8443 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny<false>(float const*, unsigned char const*, unsigned short const*, unsigned char const*, unsigned short const*, float*, int, long, long long const*, int, int, float, int, int) | 6.1107 | 42460 | 23.1753 | 984.0243 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 6, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 5.9116 | 28483 | 33.4219 | 951.9553 |
| void strata::kernels::(anonymous namespace)::native_mmvq_slots_kernel<strata::kernels::(anonymous namespace)::Q2KTraits, 1, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, int, int) | 4.8514 | 11328 | 68.9654 | 781.2397 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 6, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 4.7613 | 34430 | 22.2691 | 766.7243 |
| void strata::poly::(anonymous namespace)::gemv_rows_kernel<float>(float const*, float const*, float const*, float*, float*, int, int, int, int) | 4.4204 | 64160 | 11.0946 | 711.8279 |
| strata::poly::(anonymous namespace)::add_scaled_kernel(strata::poly::ScaledRows, int, int) | 2.9045 | 56639 | 8.2579 | 467.7181 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 7, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 2.8741 | 12012 | 38.5297 | 462.8189 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 5, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 2.5576 | 13013 | 31.6503 | 411.8648 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 7, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 2.3364 | 14520 | 25.9121 | 376.2430 |
| void strata::poly::(anonymous namespace)::head_norm_rope_kernel<true>(float const*, int, float const*, float*, int, int, int, float, float const*, long long, float, int const*, int, long long const*, int, strata::poly::RopeYarn) | 2.0808 | 84920 | 3.9458 | 335.0743 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 5, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 2.0293 | 15730 | 20.7744 | 326.7810 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 1.7881 | 64240 | 4.4822 | 287.9370 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 2, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.4519 | 8736 | 26.7636 | 233.8064 |
| strata::kernels::(anonymous namespace)::native_quantize_q8_1_kernel(float const*, strata::kernels::(anonymous namespace)::Q81Block*, int) | 1.4144 | 121682 | 1.8718 | 227.7686 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny_merge<4>(float const*, float*, int, int) | 1.2868 | 42460 | 4.8801 | 207.2099 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 2, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.1112 | 10560 | 16.9456 | 178.9457 |
| strata::poly::(anonymous namespace)::copy2_kernel(unsigned int const*, unsigned int*, int, unsigned int const*, unsigned int*, int) | 1.0346 | 32954 | 5.0555 | 166.5986 |
Candidate BGEN steps: 803; native_add_rms_norm_q8_1_kernel<512> dispatches 64240 / 80. Phase boundary can include admission/retirement dispatches; not independently verified as exact.

| Identifiable kernel category | total ms | ms/candidate step |
|---|---:|---:|
| MoE identifiable | 6318.2800 | 7.8683 |
| GDN/snapshot identifiable | 1483.9552 | 1.8480 |
| Attention identifiable | 1339.2972 | 1.6679 |
| Unattributed/shared | 6626.6452 | 8.2524 |
| YaRN/head norm combined | 335.0743 | 0.4173 |
| Wall minus GPU union (not pure host) | 15341.4371 | 19.1052 |
| Total wall | 31444.6890 | 39.1590 |


# B-all4-c4-preloadprofile kernel ledger

Phase boundaries are host-monotonic first preload (when present) or send to last BADM and last BADM to last BDONE; startup/teardown excluded. Device kernel intervals crossing phase boundaries are excluded. Summed GPU time can exceed wall due to overlapping queues. Host residual is wall minus interval union; includes waits, copies, scheduling, launch overhead and is not pure CPU compute.

## prefill
Wall 50159.032 ms; GPU kernel sum 31979.080 ms; GPU kernel union 31979.080 ms; wall minus union 18179.952 ms; 223903 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::i8m_kernel<8, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 27.2011 | 19840 | 438.4411 | 8698.6716 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 14.1621 | 6656 | 680.4274 | 4528.9245 |
| Cijk_Alik_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 7.7880 | 7037 | 353.9185 | 2490.5242 |
| void herd::leapquant::(anonymous namespace)::leap_wy_state<true>(float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk const*, float*, float*, int, int, int) | 7.6190 | 7560 | 322.2863 | 2436.4843 |
| Cijk_Ailk_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 6.9075 | 5816 | 379.8090 | 2208.9689 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 5.7879 | 3328 | 556.1657 | 1850.9196 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 5.1109 | 2560 | 638.4416 | 1634.4105 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 4, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 3.0727 | 1152 | 852.9799 | 982.6328 |
| herd::bfla::(anonymous namespace)::score_drift_tiles(herd::bfla::(anonymous namespace)::Prototype const*, float const*, int, int, herd::bfla::(anonymous namespace)::TileSpec, int, int const*, herd::bfla::GroupRoute const*, herd::bfla::(anonymous namespace)::DriftPeaks*) | 2.2724 | 4400 | 165.1607 | 726.7071 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.8233 | 1280 | 455.5220 | 583.0682 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<32, 64, 4, 4>(float const*, float const*, float*, int, int, int) | 1.8156 | 2560 | 226.8036 | 580.6172 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.5848 | 576 | 879.8520 | 506.7948 |
| herd::turbo3::(anonymous namespace)::ov_softmax_block_f32(float*, int, int, long, long, int, int, int, int, long, float*, float*, float*, bool, int const*, int const*, int, bool, __half*, int const*) | 1.3384 | 7037 | 60.8234 | 428.0143 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 1.1158 | 5760 | 61.9495 | 356.8290 |
| Cijk_Ailk_Bljk_HSS_BH_MT128x32x16_SE_AMAS0_BL1_BS1_EPS0_GLVWA1_GLVWB1_GRVW1_GSU3_GSUAMB_ISA000_IU1_K1_KLS_LDL1_LRVW1_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT8_2_USFGROn1_VAW1_VSn1_VW1_VWB1_WS64_WG16_16_1_WGM8 | 1.0801 | 1221 | 282.8756 | 345.3911 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<16, 64, 2, 4>(float const*, float const*, float*, int, int, int) | 1.0325 | 2560 | 128.9731 | 330.1712 |
| strata::poly::(anonymous namespace)::moe_sum_kernel(float const*, float const*, float*, int, int) | 0.9119 | 2720 | 107.2123 | 291.6176 |
| strata::kernels::(anonymous namespace)::i8m_quantize4_kernel(float const*, int const*, long long, int, long long, unsigned int*, float*, float*) | 0.8711 | 22656 | 12.2957 | 278.5704 |
| herd::leapquant::(anonymous namespace)::leap_wy_coefficients(float const*, float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk*, int, int, int) | 0.8327 | 7680 | 34.6734 | 266.2919 |
| strata::poly::(anonymous namespace)::conv4_silu_rows_kernel(float const*, float const*, float const*, float*, int) | 0.7931 | 1920 | 132.0987 | 253.6296 |

## decode
Wall 11133.518 ms; GPU kernel sum 5543.003 ms; GPU kernel union 5543.003 ms; wall minus union 5590.515 ms; 429382 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<18, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, unsigned long, int, int) | 17.6273 | 20540 | 47.5698 | 977.0832 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny<false>(float const*, unsigned char const*, unsigned short const*, unsigned char const*, unsigned short const*, float*, int, long, long long const*, int, int, float, int, int) | 11.2305 | 10730 | 58.0156 | 622.5078 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 3, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 8.3085 | 16471 | 27.9606 | 460.5398 |
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<21, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, unsigned long, int, int) | 7.4237 | 7900 | 52.0884 | 411.4985 |
| herd::leapquant::(anonymous namespace)::leap_gdn_state_seqs_kernel(float const*, float const*, float const*, herd::leapquant::SeqBatch, float*, int, int, int, int) | 6.9084 | 11850 | 32.3152 | 382.9352 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 3, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 6.4697 | 19910 | 18.0118 | 358.6142 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 2, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 5.7188 | 12103 | 26.1915 | 316.9959 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 2, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 4.3221 | 14630 | 16.3755 | 239.5731 |
| void strata::poly::(anonymous namespace)::gemv_rows_kernel<float>(float const*, float const*, float const*, float*, float*, int, int, int, int) | 4.2119 | 30000 | 7.7822 | 233.4651 |
| void strata::kernels::(anonymous namespace)::native_mmvq_slots_kernel<strata::kernels::(anonymous namespace)::Q2KTraits, 1, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, int, int) | 3.5006 | 3160 | 61.4041 | 194.0370 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 4, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 3.1319 | 5551 | 31.2738 | 173.6010 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 2.5809 | 31600 | 4.5271 | 143.0568 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 4, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 2.4677 | 6710 | 20.3849 | 136.7825 |
| strata::poly::(anonymous namespace)::add_scaled_kernel(strata::poly::ScaledRows, int, int) | 2.2016 | 15800 | 7.7237 | 122.0337 |
| void strata::poly::(anonymous namespace)::head_norm_rope_kernel<true>(float const*, int, float const*, float*, int, int, int, float, float const*, long long, float, int const*, int, long long const*, int, strata::poly::RopeYarn) | 1.6120 | 21460 | 4.1638 | 89.3550 |
| strata::kernels::(anonymous namespace)::native_quantize_q8_1_kernel(float const*, strata::kernels::(anonymous namespace)::Q81Block*, int) | 1.5747 | 47795 | 1.8263 | 87.2865 |
| herd::saw4::(anonymous namespace)::encode_rows_kernel(float const*, herd::saw4::RowCaches, int, int, long long const*) | 1.3284 | 7900 | 9.3208 | 73.6341 |
| void strata::kernels::(anonymous namespace)::native_small_mmvq_kernel<strata::kernels::(anonymous namespace)::Q80Block, 8, false>(strata::kernels::(anonymous namespace)::Q80Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int) | 1.2488 | 5420 | 12.7716 | 69.2221 |
| strata::poly::(anonymous namespace)::copy2_kernel(unsigned int const*, unsigned int*, int, unsigned int const*, unsigned int*, int) | 0.9457 | 16250 | 3.2258 | 52.4193 |
| strata::poly::(anonymous namespace)::conv4_silu_seqs_kernel(float const*, strata::poly::SeqStates, float const*, float*, int) | 0.9154 | 11850 | 4.2819 | 50.7404 |
Candidate BGEN steps: 395; native_add_rms_norm_q8_1_kernel<512> dispatches 31600 / 80. Phase boundary can include admission/retirement dispatches; not independently verified as exact.

| Identifiable kernel category | total ms | ms/candidate step |
|---|---:|---:|
| MoE identifiable | 1633.0821 | 4.1344 |
| Attention identifiable | 746.7842 | 1.8906 |
| Unattributed/shared | 2574.0899 | 6.5167 |
| GDN/snapshot identifiable | 499.6913 | 1.2650 |
| YaRN/head norm combined | 89.3550 | 0.2262 |
| Wall minus GPU union (not pure host) | 5590.5149 | 14.1532 |
| Total wall | 11133.5176 | 28.1861 |


# B-all4-c8-preloadprofile kernel ledger

Phase boundaries are host-monotonic first preload (when present) or send to last BADM and last BADM to last BDONE; startup/teardown excluded. Device kernel intervals crossing phase boundaries are excluded. Summed GPU time can exceed wall due to overlapping queues. Host residual is wall minus interval union; includes waits, copies, scheduling, launch overhead and is not pure CPU compute.

## prefill
Wall 127535.210 ms; GPU kernel sum 64508.706 ms; GPU kernel union 64508.409 ms; wall minus union 63026.801 ms; 529857 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::i8m_kernel<8, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 26.6327 | 39680 | 432.9733 | 17180.3813 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 13.9443 | 13312 | 675.7283 | 8995.2958 |
| Cijk_Alik_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 7.6990 | 14041 | 353.7146 | 4966.5061 |
| void herd::leapquant::(anonymous namespace)::leap_wy_state<true>(float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk const*, float*, float*, int, int, int) | 7.4636 | 15120 | 318.4312 | 4814.6805 |
| Cijk_Ailk_Bljk_HSS_BH_MT64x32x8_SE_AMAS2_BL1_BS1_EPS0_GLVWA2_GLVWB1_GRVW2_GSU1_GSUASB_ISA000_IU1_K1_KLS_LDL1_LRVW2_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT4_2_USFGROn1_VAW2_VSn1_VW2_VWB2_WS64_WG16_16_1_WGM8 | 6.8311 | 11615 | 379.3929 | 4406.6482 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<18, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 5.7203 | 6656 | 554.4032 | 3690.1076 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 8, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 5.4170 | 26156 | 133.6005 | 3494.4558 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 4, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 3.0229 | 2304 | 846.3564 | 1950.0051 |
| herd::bfla::(anonymous namespace)::score_drift_tiles(herd::bfla::(anonymous namespace)::Prototype const*, float const*, int, int, herd::bfla::(anonymous namespace)::TileSpec, int, int const*, herd::bfla::GroupRoute const*, herd::bfla::(anonymous namespace)::DriftPeaks*) | 2.2409 | 8800 | 164.2683 | 1445.5612 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<32, 64, 4, 4>(float const*, float const*, float*, int, int, int) | 1.7856 | 5120 | 224.9725 | 1151.8591 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<10, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.5699 | 1152 | 879.1215 | 1012.7480 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 2, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.4805 | 12918 | 73.9322 | 955.0556 |
| herd::turbo3::(anonymous namespace)::ov_softmax_block_f32(float*, int, int, long, long, int, int, int, int, long, float*, float*, float*, bool, int const*, int const*, int, bool, __half*, int const*) | 1.3261 | 14041 | 60.9229 | 855.4180 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 1.1779 | 11520 | 65.9603 | 759.8626 |
| void strata::kernels::(anonymous namespace)::i8m_kernel<21, 1, 64, false>(unsigned char const*, unsigned long, unsigned long, int, int, unsigned char const*, float const*, float const*, int const*, int, int const*, int const*, long long const*, float*, long long) | 1.1140 | 43168 | 16.6474 | 718.6365 |
| Cijk_Ailk_Bljk_HSS_BH_MT128x32x16_SE_AMAS0_BL1_BS1_EPS0_GLVWA1_GLVWB1_GRVW1_GSU3_GSUAMB_ISA000_IU1_K1_KLS_LDL1_LRVW1_MMFSC_NLCA1_NLCB1_PGR0_PLR1_SIA1_SU32_SUM0_SUS256_SVW4_TT8_2_USFGROn1_VAW1_VSn1_VW1_VWB1_WS64_WG16_16_1_WGM8 | 1.0486 | 2426 | 278.8403 | 676.4665 |
| void strata::poly::(anonymous namespace)::gemm_tile_kernel<16, 64, 2, 4>(float const*, float const*, float*, int, int, int) | 1.0144 | 5120 | 127.8051 | 654.3622 |
| strata::poly::(anonymous namespace)::moe_sum_kernel(float const*, float const*, float*, int, int) | 0.9064 | 5120 | 114.2062 | 584.7356 |
| strata::kernels::(anonymous namespace)::i8m_quantize4_kernel(float const*, int const*, long long, int, long long, unsigned int*, float*, float*) | 0.8720 | 45312 | 12.4150 | 562.5473 |
| herd::leapquant::(anonymous namespace)::leap_wy_coefficients(float const*, float const*, float const*, herd::leapquant::(anonymous namespace)::WyChunk*, int, int, int) | 0.8125 | 15360 | 34.1244 | 524.1503 |

## decode
Wall 19752.330 ms; GPU kernel sum 9208.619 ms; GPU kernel union 9208.619 ms; wall minus union 10543.711 ms; 585003 dispatches.

| Kernel | % summed GPU | Calls | µs/call | total ms |
|---|---:|---:|---:|---:|
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<18, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, unsigned long, int, int) | 20.7864 | 38688 | 49.4764 | 1914.1434 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny<false>(float const*, unsigned char const*, unsigned short const*, unsigned char const*, unsigned short const*, float*, int, long, long long const*, int, int, float, int, int) | 13.6606 | 21670 | 58.0504 | 1257.9517 |
| void strata::kernels::(anonymous namespace)::mmvq_slots_kernel<21, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, unsigned long, int, int) | 8.7138 | 14876 | 53.9404 | 802.4172 |
| herd::leapquant::(anonymous namespace)::leap_gdn_state_seqs_kernel(float const*, float const*, float const*, herd::leapquant::SeqBatch, float*, int, int, int, int) | 7.1514 | 13410 | 49.1088 | 658.5486 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 6, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 4.9166 | 13195 | 34.3120 | 452.7474 |
| void strata::kernels::(anonymous namespace)::native_mmvq_slots_kernel<strata::kernels::(anonymous namespace)::Q2KTraits, 1, strata::kernels::MmvqSlots>(strata::kernels::MmvqSlots, int, int) | 4.2987 | 5952 | 66.5073 | 395.8514 |
| void strata::poly::(anonymous namespace)::gemv_rows_kernel<float>(float const*, float const*, float const*, float*, float*, int, int, int, int) | 4.0578 | 35120 | 10.6398 | 373.6689 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 6, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 3.9377 | 15950 | 22.7342 | 362.6105 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 5, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 3.4223 | 10010 | 31.4833 | 315.1483 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 5, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 2.7010 | 12100 | 20.5556 | 248.7228 |
| strata::poly::(anonymous namespace)::add_scaled_kernel(strata::poly::ScaledRows, int, int) | 2.6322 | 29758 | 8.1453 | 242.3873 |
| void strata::poly::(anonymous namespace)::head_norm_rope_kernel<true>(float const*, int, float const*, float*, int, int, int, float, float const*, long long, float, int const*, int, long long const*, int, strata::poly::RopeYarn) | 1.8760 | 43340 | 3.9860 | 172.7551 |
| void strata::kernels::(anonymous namespace)::native_add_rms_norm_q8_1_kernel<512>(float*, float const*, float const*, float*, strata::kernels::(anonymous namespace)::Q81Block*, int, float) | 1.7684 | 35760 | 4.5538 | 162.8448 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 4, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.5389 | 4641 | 30.5338 | 141.7072 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 3, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.5055 | 4732 | 29.2985 | 138.6403 |
| strata::kernels::(anonymous namespace)::native_quantize_q8_1_kernel(float const*, strata::kernels::(anonymous namespace)::Q81Block*, int) | 1.3396 | 65965 | 1.8701 | 123.3621 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 7, 4, 2, false, false>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.3001 | 3185 | 37.5883 | 119.7188 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 4, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.2102 | 5610 | 19.8656 | 111.4461 |
| void strata::kernels::(anonymous namespace)::native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>, 3, 4, 1, false, true>(strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, strata::kernels::(anonymous namespace)::Q81Block const*, float*, int, int, strata::kernels::(anonymous namespace)::SmallTraits<strata::kernels::(anonymous namespace)::Q80Block, 8>::Block const*, float*, int) | 1.1943 | 5720 | 19.2273 | 109.9802 |
| void herd::turbo3::(anonymous namespace)::ov_saw_skinny_merge<4>(float const*, float*, int, int) | 1.1267 | 21670 | 4.7877 | 103.7497 |
Candidate BGEN steps: 447; native_add_rms_norm_q8_1_kernel<512> dispatches 35760 / 80. Phase boundary can include admission/retirement dispatches; not independently verified as exact.

| Identifiable kernel category | total ms | ms/candidate step |
|---|---:|---:|
| MoE identifiable | 3211.8901 | 7.1854 |
| Attention identifiable | 1446.4195 | 3.2358 |
| GDN/snapshot identifiable | 798.6788 | 1.7868 |
| Unattributed/shared | 3578.8757 | 8.0064 |
| YaRN/head norm combined | 172.7551 | 0.3865 |
| Wall minus GPU union (not pure host) | 10543.7106 | 23.5877 |
| Total wall | 19752.3298 | 44.1887 |



