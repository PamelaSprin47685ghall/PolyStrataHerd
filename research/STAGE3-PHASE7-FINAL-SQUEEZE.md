# Stage 3 Phase 7A: offline dispatch and graph forensic audit

**Status: completed bounded offline audit under the Steward's T-576–T-579 ruling; not a Phase-7B performance certification.** Frozen K-060 image SHA-256 `c5cdc7ed66b7d4fc0b2a241a9b8698a3ca1c261f590fe57b152bc62459a051c7`. The evidence supports a complete measured kernel census and a definitive diagnosis of the reported full-C graph misses. It does **not** contain physical DRAM byte counters, all kernel arguments, or post-change executions. Therefore it cannot establish exact physical rooflines, an exact CP-bubble attribution, a demonstrated safe fix reaching 95% in all nine cells, or feasibility/certification of every floor. A single-pair strike also cannot establish the required multi-pair certification. All roofline ideas below are explicitly conditional, not measured speedups.

## Reproducible raw dispatch census

`build/wip-sage/k063-evidence/audit.py` independently reads the original `*_kernel_trace.csv`, result and stderr files, follows `k060-evidence/report.py`'s admission-to-first-retirement full-C bounds, and takes the intervals between consecutive GPU `likeliest_kernel` end markers after dropping the first sample. Exact raw kernel-name, count, GPU-nanosecond, per-round and percentage rows are in `build/wip-sage/k063-evidence/{A-all4-c8-revisedprofileoutermasked,B-all4-c8-preloadprofileoutermasked}-census.csv`. For each capture the independently accumulated count and nanoseconds **exactly equal every kernel entry** in retained `profile-summary.json`. The CSV includes all templates, not top 15; counts and durations sum to 100% (up to displayed floating-point rounding).

| Capture | complete rounds | dispatches total / round | sum GPU ns / ms per round | kernel names | marker wall ms/round | wall minus sum ms/round |
|---|---:|---:|---:|---:|---:|---:|
| A8 copy | 17 | 13,451 / 791.235294 | 315,847,660 / 18.579274 | 61 | 26.395148 | 7.815874 |
| Warm B8 copy | 14 | 11,221 / 801.500000 | 327,826,286 / 23.416163 | 62 | 31.928088 | 8.511925 |

The latter differences are **not** a per-dispatch command-processor bubble measurement: marker intervals may include inter-dispatch gaps, waiting, other streams, overlap, host/device marker semantics and instrumentation. Dividing by dispatch count would be an unsupported attribution, and would not predict savings from fusion.

Unambiguous namespace partition, not a claim of operation ownership:

| Capture | grouped_moe calls / GPU ms per round | leapquant | hachi | all other namespaces |
|---|---:|---:|---:|---:|
| A8 | 444 / 13.653799 | 60.235294 / 2.125973 | 0 / 0 | 287 / 2.799502 |
| B8 | 444 / 15.464898 | 60.5 / 2.576591 | 30 / 4.172498 | 267 / 1.202176 |

In particular the 267 B8 calls include MoE-related native `moe_sum_kernel` and `axpy_kernel`; it is not legitimate to call every one non-MoE. Exact important native/other kernel rows (B8 and A8 calls, then B8 and A8 ms per round): `native_add_rms_norm_q8_1_kernel` 80/80, 0.364257/0.358238; `native_quantize_q8_1_kernel` 41/41, 0.108671/0.097261; `moe_sum_kernel` 40/40, 0.134946/0.132405; `axpy_kernel` 40/40, 0.074431/0.071344; `batched_rope` 20/20, 0.092094/0.090732; `encode_rows_kernel` 20/20, 0.172471/0.168417; `rotate_h128_kernel` 10/10, 0.035980/0.033339; `mul_sigmoid_kernel` 10/10, 0.024703/0.023652. Full exact symbol spelling and all other entries are in the CSVs. The assumed ~217 depends on a classification not specified by the raw trace; no residual is hidden by the namespace partition.

B8 grouped examples: `tiled_experts` 83 calls / 7.798584 ms, `batched_q8` 161 / 6.095067 ms, `dense_short_q8` 40 / 0.352056 ms, `route_and_group` 40 / 0.382179 ms. Templates and R-distribution are disaggregated in CSV. Note that the 161 batched calls include the output head, and the 444 grouped namespace calls include more than expert matrix products.

## Graph-miss keys: row cardinality, not a demonstrated Hachi split transition

`audit.py` exports every full-C missed key, timing, ordinal, offers and cache state to `build/wip-sage/k063-evidence/B-all4-c{6-preload,6-cold,8-cold}strikemasked-graph-misses.csv`. Half means the exact `score.py` split of full-C graph events at `floor(N/2)`; the second half is the scoreboard's steady window. Each full raw key is preserved in the CSV. All these misses have picks=1 and a constant suffix consisting of active-slot count then ten repeats of `0,0,0,0,383`. Thus, for these cases, the first integer `-r` changes and Hachi launch-shape fields do not. `decode.cpp:120-135,163-170` establishes `r = sum(1+offered)` and stores `-r` as the first key component; `seams.cpp:2470-2477` stores dense split/width and three compact split counts per attention layer. The value 383 is the rank-80 combined x-grid bound, **not** an individually resolved split count.

| Cell | full-C graph samples | first-half miss step:R | second-half miss step:R | full / second-half hit |
|---|---:|---|---|---:|
| Warm B6 | 133 | 7:6, 8:9, 14:12, 16:8, 19:11, 22:14, 33:13, 35:10 | 139:7 | 124/133 = 93.233%; 66/67 = 98.507% |
| Cold B6 | 107 | 2:6, 3:9, 9:12, 30:14 | 76:10, 79:13, 82:8, 85:11, 88:7 | 98/107 = 91.589%; 49/54 = 90.741% |
| Cold B8 | 123 | 2:8, 3:11, 6:14, 15:16 | 82:12, 83:9, 84:15, 90:13, 113:10 | 114/123 = 92.683%; 57/62 = 91.935% |

No listed miss evicted a graph; they are first observations of distinct cardinalities, not demonstrated capacity thrash. Identical offer *slot masks* can have different R because offer lengths vary, and dropping `offers_packed & 0xaaaa` cannot collapse different actual R. After a retirement, active count also changes; exports intentionally match full-C scoring, not the subsequent occupancy tail.

**Safe direction, not a proven fix:** retain R and all launch-shape/epoch-relevant distinctions unless a new execution representation makes them genuinely shape-independent. One option is capture/warm each legally reachable R using real, valid descriptors after sealing and before timed full-C, with explicit capture state/scratch restoration and memory accounting; another is bounded bucketed R with fully initialized dummy rows and masked effects everywhere, including routing, causal positions, writes, logits and sampling. Both require correctness, memory, timing and full-9-cell measurements; captures may themselves be expensive and affect admission. Simply deleting `-r`, pretending a smaller capture executes a larger R, or padding only the lookup key is unsafe: the closure uses r in every layer, output and copy length, and Hachi `queries` determines launch grids. No offline evidence proves either proposal reaches >=95% for all cells.

## Counterfactual draft-count quantization

`build/wip-sage/k063-evidence/quantization.py` replays each original masked graph trace chronologically, sets D=R−active, rounds D up to the nearest listed bucket, substitutes R=active+bucket, and retains all other observed key fields. An initially empty, unlimited projected-key set produces the results below; full-C bounds and second-half split match K-060 `score.py`. No source trace has evictions. This is [INFERENCE] key-identity replay only: it does not change executions or validate capture compatibility, scratch, masked dummy rows, correctness, latency or memory. A real implementation must construct and execute correctly padded graphs, not merely change keys.

```csv
cell,buckets,full_events,full_hits,steady_events,steady_hits,full_percent,steady_percent,distinct_padded_full_keys,invalid_rows,evictions_in_source
A-all4-c4-revisedstrikemasked,0/1/3/6/8,263,259,132,132,98.47908745247149,100.0,4,0,0
A-all4-c4-revisedstrikemasked,0/3/6/8,263,259,132,132,98.47908745247149,100.0,4,0,0
A-all4-c6-revisedstrikemasked,0/1/3/6/8,236,231,118,118,97.88135593220339,100.0,5,0,0
A-all4-c6-revisedstrikemasked,0/3/6/8,236,231,118,118,97.88135593220339,100.0,5,0,0
A-all4-c8-revisedstrikemasked,0/1/3/6/8,282,277,141,141,98.22695035460993,100.0,5,0,0
A-all4-c8-revisedstrikemasked,0/3/6/8,282,277,141,141,98.22695035460993,100.0,5,0,0
B-all4-c4-preloadstrikemasked,0/1/3/6/8,130,126,65,64,96.92307692307692,98.46153846153847,4,0,0
B-all4-c4-preloadstrikemasked,0/3/6/8,130,127,65,65,97.6923076923077,100.0,3,0,0
B-all4-c6-preloadstrikemasked,0/1/3/6/8,133,128,67,66,96.2406015037594,98.50746268656717,5,0,0
B-all4-c6-preloadstrikemasked,0/3/6/8,133,129,67,67,96.99248120300751,100.0,4,0,0
B-all4-c8-preloadstrikemasked,0/1/3/6/8,145,141,73,73,97.24137931034483,100.0,4,0,0
B-all4-c8-preloadstrikemasked,0/3/6/8,145,141,73,73,97.24137931034483,100.0,4,0,0
B-all4-c4-coldstrikemasked,0/1/3/6/8,142,138,71,70,97.1830985915493,98.59154929577464,4,0,0
B-all4-c4-coldstrikemasked,0/3/6/8,142,139,71,71,97.88732394366197,100.0,3,0,0
B-all4-c6-coldstrikemasked,0/1/3/6/8,107,102,54,53,95.32710280373831,98.14814814814815,5,0,0
B-all4-c6-coldstrikemasked,0/3/6/8,107,103,54,54,96.26168224299066,100.0,4,0,0
B-all4-c8-coldstrikemasked,0/1/3/6/8,123,118,62,61,95.9349593495935,98.38709677419355,5,0,0
B-all4-c8-coldstrikemasked,0/3/6/8,123,119,62,62,96.7479674796748,100.0,4,0,0
```

## Roofline: what is and is not measurable

The card's 512 GB/s is nominal decimal bandwidth, not measured achieved bandwidth. Seal logs report 62 MiB slab per slot over ten layers, so B8 is 520,093,696 bytes. A hypothetical single read at 512,000,000,000 B/s takes **1.015808 ms**, not 0.97 ms; this is a byte/bandwidth comparison for the *whole slab*, not a valid DRAM lower bound for this kernel (not all slab bytes are necessarily touched; caches may satisfy requests). B8 copy's measured scan is 3.607336 ms/round, 10 dispatches; prepare is 0.139863 and merge 0.425299 ms. The nominal difference from the slab quotient is not a realizable speedup.

Source accounting: for rank 80, `hachi_decode_skinny_factor` stages 64 RoPE + 80 key + 96 value = 240 coded bytes/row and three half scales = 6 bytes/row, for 246 logical bytes per full panel row, before queries, partial outputs, exact/EB/live scan and padding; 32-row panels are staged by aligned `uint4` (16-byte) loads. `hc_decode_skinny` exact-path K and V read 8 × 16 = 128 bytes each per key/head row, plus two 16-bit K scales and two 16-bit V scales logically, while eight K-scale lane loads repeat those two values at instruction level. Four query rows sharing a slot have shared bank pointers but independently launched y-indexed CTAs and independent causal visible, scores and softmax states; repeated logical data loads do not imply four DRAM reads. `plan_decode_slots` computes exact/compact/factor split counts from sealed rows, workspace and retained EB; the trace provides only 383 total maximum, so its constituent split counts cannot be reconstructed from the CSV alone. There is no measured physical transaction-byte count in K-060, no exact duplicate-DRAM estimate and no proven headroom.

K-060 standalone `seal-auto-{A1,A2,B1,B2}.log` 16K C8 auto-route wall is 807.871/788.827/790.222/857.584 ms, not an exact EB-only cost. The single 62 MiB per-slot slab already includes ten layers and not just the factor bank. EB stats+scores fusion is a hypothesis; preserving both head scores, selection, sort/tie semantics, numerical parity, stream ordering and VMM lifetime is required before crediting savings. Seal, head dispatch and admission work may overlap; never add their standalone times as independent wall savings.

For grouped MoE, the 15.464898 ms B8 namespace total is a sample over R=8..16, not evidence for C=1..3 post-admission tail or an exact 13.5 ms across C=1..8. `grouped.hip` shows row-pair reuse in tiled experts, activation reuse in `batched_q8`, K=512 `dense_short_q8`, and a separate `Head=true` Q8 path. Existing trace reports kernels and launch shapes, not physical bytes, expert-index locality, exact matrix shapes/weights at each dispatch, or tail profiles; 512 GB/s alone gives no defensible exact headroom. The A8 profile prefill aggregates 3,187.884 ms Q8 and 1,528.759 ms IQ3 GPU durations across its instrumented run, not serial admission time; unprofiled admission is 7.350160/10.868879/14.391264 s for A4/6/8. No exact partition of those wall durations exists in these evidence files.

## Locked floors: exact shortfalls, not a feasibility proof

Copy K-060 single-pair observations from `matrix-summary.json`; Full-C per-C emitted is `1000*C/full`; targets are 320/400/450 A and 300/375/425 B, Post 300/375/420 A and 275/345/390 B. Rounded figures below; see source for exact data and no-copy values.

| Cell | Full-C -> floor | Post -> floor | Full-C ms -> budget | BT full share % | E2E copy/no ratio |
|---|---|---|---|---:|---:|
| A4 | 339.049 -> 320 | 277.139 -> 300 | 11.798 -> 12.500 | 83.562 | 1.037334 |
| A6 | 420.884 -> 400 | 343.438 -> 375 | 14.256 -> 15.000 | 82.355 | 1.006697 |
| A8 | 449.674 -> 450 | 387.042 -> 420 | 17.791 -> 17.778 | 90.729 | 0.989942 |
| Warm B4 | 268.768 -> 300 | 227.466 -> 275 | 14.883 -> 13.333 | 88.824 | 0.998467 |
| Warm B6 | 317.812 -> 375 | 274.555 -> 345 | 18.879 -> 16.000 | 92.157 | 1.018292 |
| Warm B8 | 343.788 -> 425 | 308.178 -> 390 | 23.270 -> 18.824 | 95.441 | 1.102677 |
| Cold B4 | 245.583 -> 300 | 231.649 -> 275 | 16.288 -> 13.333 | 77.157 | 0.998973 |
| Cold B6 | 275.755 -> 375 | 271.387 -> 345 | 21.758 -> 16.000 | 62.288 | 1.002193 |
| Cold B8 | 292.722 -> 425 | 249.440 -> 390 | 27.330 -> 18.824 | 70.490 | 0.982164 |

A4/6/8 E2E 139.078/155.181/164.146 vs 143.08/160.2/165.6: with each run's fixed total emitted-token count, required wall reductions are 0.4119/0.6202/0.2191 s, not necessarily reductions in admission alone. Post copy fails 9/9; full copy fails 7/9, graph full 3/9, BT-share 5/9, copy>nocopy E2E 4/9. Nocopy full and post also fail 9/9; relative and absolute criteria must not be conflated. `locked-floor-summary.log` gives all gates including admission, refill, graph steady and relative Full-C. Workload, acceptance and overlap are not fixed when implementations change. Consequently **feasibility is unresolved**, not proved or disproved by subtracting kernel totals: cold B8 needs 8.506 ms per-C emitted improvement while warm B8 needs 4.447 ms, and low-occupancy tails and BT share require independent work.

## Conditional file-disjoint Phase-7B investigations; no performance promises

The 57 K-060 seams have 57 distinct VAs. `objdump` of the frozen image shows 16 `90` bytes at `Qwen35::layer_tail` `0x15639c0`, `Qwen35::layer_head` `0x156de60`, and `Qwen35::output_rows` `0x1563b40`; all three are absent from all 57 live VAs. `native_add_rms_norm_q8_1` at `0x1634510` is also absent, with bytes `66 66 66 66 66 2e 66 0f 1f 84 00 00 02 00 00 90`. Actual runtime patch/install and semantics remain unverified; preserve hook-TU padding (`HOOK_UPSTREAM_TUS` / HIP host pad) in any future build. Already owned: `Engine::lin_pair` `0x14e12f0` (grouped-moe), `Qwen35::moe_shared` `0x1564490` (grouped-moe), `Qwen35::attn` `0x156d3c0` (turboquant), each 16 single-byte NOPs. Do not double-hook those addresses or promote compiler-private closures as new seams. `layer_tail` only launches `axpy`; a new head/tail hook is merely a potential integration point, not evidence a cross-layer fusion is semantically legal or profitable. Do not hook both head/tail and native norm blindly; first prove call ownership and avoid duplicate interception.

| Workstream | exclusive proposed file ownership | integration and gating |
|---|---|---|
| Graph cardinality | `features/batch-copy-draft/src/decode.cpp` and its own tests | No new upstream seam; existing step owner. Investigate capture prewarm vs correct padding, restore state, test mixed R, graph epochs, eviction, masked writes and all nine rates. |
| Hachi scan and auto-route | `features/turboquant-kv/src/hachi_attention.hip`, `src/seams.cpp`, its own tests | Existing turboquant ownership, no duplicate seam. Independent causal state for shared factor loads; bound scratch and measured peak; isolate EB stats and selection; physical byte counters, parity, 9-cell runs. |
| Grouped MoE and admission | `features/grouped-moe/src/` and grouped tests | Existing grouped ownership including lin_pair; investigate tiled expert locality, head, Q8 and prefill; measure C=1..8 and occupancy tails; compare separate and combined. |
| Native residual fusion, conditional | new self-contained module files and its own tests only, plus its own separately assigned feature registration | Candidate unused `layer_tail`/`layer_head` pads above; cross-layer semantic safety, ABI, memory and graph behavior must be proved first. Do not edit grouped, Hachi or batch files. Registration in shared build files is serialized integration, not parallel ownership. |

These are file-disjoint *investigation ownership*, not a validated implementation plan or a claim that the proposed seams actually support the stated fusion. Before any new seam, re-check the then-live complete seam inventory and prologue bytes on the new binary; integration may change both. The phase requires a separately authorized GPU campaign for actual bandwidth, launch eligibility, parity, EOS, VRAM and all locked multi-pair gates. No GPU/build was run by this audit.
