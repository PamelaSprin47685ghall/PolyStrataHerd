# Stage 3 Phase 4A — canonical gap audit (working evidence)

Canonical SHA-256: `a47191afaeae96340446e5d8cc1b9a8020ced47e640ef3b3a5c6f258e2d2230b`. This is a forensic audit, not a claim that the Stage-2 gates passed. K-046 evidence uses fixed-budget `--eos-ids 2147483647` for the rate matrix and separately verifies native-EOS parity. No such override is an acceptable production optimization. Numbers below are measured unless marked [INFERENCE]. Source worktree already contained K-046 product modifications; `k047-evidence/integrity.log` records its initial status and confirms upstream clean and image hash.

## Locked gates and arithmetic

Percentages are required rate improvements `(floor/measured - 1)*100`, not the fraction of the floor missed. E2E seconds are `counts.all / measured - counts.all / floor`; negative means headroom, not a saving. Source: `build/wip-sage/k046-evidence/matrix-summary.json`, definitions `score.py:38-116`.

| Cell | Full measured/floor | Post measured/floor | Admission measured/cap (s) | E2E measured/floor | Full/post/E2E improvement required % | E2E seconds to save |
|---|---:|---:|---:|---:|---:|---:|
| A4 | 305.542/320 | 267.327/300 | 8.020/7.50 | 130.732/143.08 | 4.73/12.22/9.45 | 1.352 |
| A6 | 379.179/400 | 329.963/375 | 12.019/11.00 | 144.152/160.20 | 5.49/13.65/11.13 | 2.135 |
| A8 | 418.144/450 | 371.954/420 | 15.692/15.00 | 153.510/165.60 | 7.62/12.92/7.88 | 1.948 |
| warm B4 | 245.181/300 | 218.513/275 | 0.128/1.50 | 213.496/196.57 | 22.36/25.85/−7.93 | −0.413 |
| warm B6 | 281.785/375 | 257.809/345 | 0.186/2.00 | 250.949/238.70 | 33.08/33.82/−4.88 | −0.314 |
| warm B8 | 309.371/425 | 284.558/390 | 0.252/2.50 | 275.970/264.91 | 37.38/37.05/−4.01 | −0.310 |
| cold B4 | 226.645/300 | 218.996/275 | 35.658/36 | 25.400/25.78 | 32.37/25.57/1.50 | 0.595 |
| cold B6 | 267.874/375 | 259.007/345 | 53.615/54 | 25.806/26.28 | 39.99/33.20/1.84 | 1.075 |
| cold B8 | 276.823/425 | 264.001/390 | 71.499/72 | 25.850/26.51 | 53.53/47.73/2.55 | 1.973 |

A admission excesses are 0.5196, 1.0189, 0.6916 s; B cold has only 0.342, 0.385, 0.501 s admission headroom. Warm B8/cold B6/cold B8 full copy:nocopy are 1.01718/1.01150/1.01458, below 1.05. Full fraction A4 82.632%, cold B4/6/8 80.69/77.45/77.01%, below 85%. Warm B8 graph full hit is 139/148=93.919%, below 95%; steady hit 73/74=98.649% is a different metric. All nine absolute Full-C and post floors fail. Relative copy-E2E must also be >1: A6/A8, warm B6/B8, cold B6/B8 fail. All other quality, physical, resident, peak and parity gates remain locked; see K-046 delivery and score artifacts.

## Wall minus GPU: what is and is not measured

`profile-gaps.py` measures intervals delimited by consecutive GPU likeliest kernels; it only retains intervals with 80 normalization launches. These are GPU marker-to-marker durations, **not** a host-side complete round. Summed kernel durations may overlap, so subtracting them is not automatically GPU idle. Kernel trace cannot attribute remaining time to CPU, runtime, scheduler, memcpy or synchronization. Microsecond attribution requires correlated HIP and host traces, and any overlapping intervals must be unioned rather than added.

| Profile | Wall ms/round | Sum kernel ms/round | Difference ms | between-marker gap ms | within-marker positive gaps ms | n |
|---|---:|---:|---:|---:|---:|---:|
| A8 inner copy | 26.318726 | 17.705683 | 8.613043 | 0.008569 | 8.604474 | 18 |
| A8 inner nocopy | 21.869460 | 15.995421 | 5.874039 | 0.008520 | 5.865519 | 22 |
| B8 inner copy | 30.934294 | 21.271355 | 9.662939 | 0.008368 | 9.654571 | 15 |
| B8 inner nocopy | 24.532625 | 17.744726 | 6.787899 | 0.008536 | 6.779362 | 22 |

Thus inner copy excess is 2.739004 ms A and 2.875040 ms B. Outer B copy is 31.416372−21.178765=10.237607 ms, not 10.15; inner is 9.662939 ms. `report.py` profile-summary A8 nocopy uses 21 rounds rather than the gap script's 22; do not combine the two cohorts. Big gaps include rare 12–14 ms outliers, so claiming a uniform per-round tax is invalid. The largest classified B8 inner copy positive gaps ≥20 µs between copy2 and next normalization sum 3.532980 ms/round across four events, highly skewed (`profile-gaps.log`); this is a location, not proof of cause or realizable savings. `batch-copy-draft/src/decode.cpp:76-198` constructs row metadata, issues copies, records/replays, and synchronizes; `third_party/upstream/engine/src/poly/main.cpp:1060-1165` drives token scheduling. Measure each before attributing cost.

## First token, seal, and memory

Observed log marker timing (ms after last BADM, timestamps are separate stdout/stderr reader observations with scheduling uncertainty):

| Cohort | First slot retirement | Last slot retirement | batch ready | graph miss log | miss duration | first BT |
|---|---:|---:|---:|---:|---:|---:|
| warm B4 | 542.24 | 641.59 | 681.58 | 691.12 | 9.027 | 707.25 |
| warm B6 | 725.58 | 902.05 | 956.96 | 967.00 | 9.535 | 985.18 |
| warm B8 | 913.65 | 1177.10 | 1259.93 | 1271.20 | 9.491 | 1290.83 |
| cold B4 | 532.87 | 637.07 | 677.59 | 688.02 | 9.533 | 703.48 |
| cold B6 | 723.26 | 907.68 | 962.12 | 973.49 | 9.517 | 991.47 |
| cold B8 | 910.21 | 1180.20 | 1262.78 | 1273.39 | 9.455 | 1294.03 |

The first 0.91 s in B8 precedes the first retirement log; this does not prove which work causes it. Later seven slot marker intervals span 263.45/269.99 ms and include work besides pure seal. Last slot → batch ready is 82.83/82.58 ms and includes tail mapping (`features/turboquant-kv/src/seams.cpp:1630-1786`). First graph miss is directly timed inside `features/batch-copy-draft/src/decode.cpp:199-220`; its ~9.5 ms is not the 1.29 s stall. Seal itself already uses four analysis streams (`hachi_attention.hip:3790-3856`); proposing simple parallelization as if it were serial is unsupported. Each slot reports 80 MiB released, 62 MiB slab, and 4,194,048-byte shared workspace; peak B8 is 15950.715–15954.676 MiB, leaving only 45.324 MiB to the 16000 cap, so an extra 62 MiB slab at peak cannot be assumed legal. [INFERENCE] Pipelining analysis or mapping might help only if exact ownership, numerical seal and transient-memory constraints hold; no measured legal saving is assigned.

## GPU and physical limits

The complete original Top-15 time and count tables for the four inner profiles are retained in `build/wip-sage/k046-evidence/live/{A-all4-c8-revisedprofileinnermasked,A-all4-c8-revisedprofileinnernocopymasked,B-all4-c8-preloadprofileinnermasked,B-all4-c8-preloadprofileinnernocopymasked}/top15-{gpu-time,dispatch-count}.csv`. Each row includes total nanoseconds and count; divide by respective `profile-summary.json` rounds 18/21/15/22. Names and counts are exact, not guessed from family prefixes.

| Family ms / dispatches per round | A copy | A no | B warm copy | B warm no |
|---|---:|---:|---:|---:|
| grouped batched Q8 | 5.8315 / 240.444 | 5.0288 / 161 | 6.1918 / 263.667 | 4.9927 / 161 |
| grouped tiled experts | 5.9929 / 83 | 5.5748 / 83 | 6.7487 / 83 | 5.7287 / 83 |
| FP32 batched | 0.4472 / 40 | 0.3791 / 40 | 0.4732 / 40 | 0.3761 / 40 |
| Hachi scan | 0 | 0 | 3.0357 / 10 | 2.5095 / 10 |
| Hachi merge | 0 | 0 | 0.3566 / 10 | 0.3155 / 10 |
| Leap verify prepare+sliced | 1.9210 / 71.667 | 1.7018 / 60 | 2.1562 / 78 | 1.6998 / 60 |
| kernel names containing keep | 0.0579 / 11.667 | 0 | 0.1024 / 18 | 0 |

These categories do not exhaust other work; they also must not be added as independent speedup projections. `features/grouped-moe/src/seams.cpp:116-163` owns the native pair and lin_raw hooks. `grouped.hip` weights and routes are shape-dependent; a live bandwidth number requires exact runtime shape/bytes or hardware memory counters, not a kernel name and execution time.

The 16-token HIP captures separate first-use misses from hits (`api-hit-miss.py`, nonexclusive API sums). A8 copy 7 graph-hit rounds have 24.120 ms wall and 17.809 ms summed kernels, versus 3 misses at 50.079 and 24.669 ms. B8 copy 8 hits have 26.928 and 20.195 ms, versus 3 misses at 77.117 and 20.863 ms. A8 no has 14 hits at 21.253 and 15.963 ms. Misses in this instrumented short capture heavily skew the mean; these small samples cannot be substituted for an unprofiled steady-state distribution.

For those short hit intervals, `timeline-union.py` unions overlaps rather than adding them: A8 copy 24.120 = GPU 17.809 + no-GPU/HIP-call-active 0.790 + no-GPU/no-HIP-call 5.521 ms; A8 no 21.253 = 15.963 + 0.418 + 4.872. B8 copy 26.928 = 20.195 + 1.171 + 5.562; B8 no 23.401 = 17.728 + 0.561 + 5.112. The final bucket includes untraced CPU, scheduling and GPU queue delays, and is not an exact host or eliminable-cost attribution. Tracing is incomplete for other runtime categories and the sample is instrumented.

T-366 isolated pair microbench (`wide-q8-pair.cpp:41-72`, `wide-q8-pair.log`) addresses 30×(8192+4096)×(2048/32)×34 = 802,160,640 weight bytes per graph pass, assuming one logical read of each weight; actual DRAM bytes are not counted. At 512×10^9 B/s, that hypothetical one-DRAM-read traffic would take at least 1.56672 ms per 30 pairs; caches may reduce physical DRAM traffic. It excludes activations, outputs, compute and launch. Paired average time for R=9/11/13/16 is 2.168840/2.306931/2.406069/2.558642 ms; weight-byte effective rates 369.86/347.72/333.39/313.51 GB/s = 72.24/67.91/65.12/61.23% of nominal. Split average is 2.597888/2.675954/2.750466/2.906263 ms; measured microbench gain 14.30/12.30/11.48/11.59 µs per pair. This is not a live payoff: live pair shape frequency and actual graph placement are unmeasured, and cache/traffic differ. The kernel trace's 263.667 B8 Q8 launches/round does not imply 30 eligible pairs.

Same-slot Hachi anchor/bonus: `hachi_attention.hip:4720-4765` builds one `SkinnySlot` per token with the same factor-bank pointers and independent scratch; `:4691-4699,4780-4793` launches independent `blockIdx.y` scans, and `:2858-2900` executes factor scan separately. Logical factor loads are duplicated, but hardware L2/DRAM traffic and speedup are unmeasured. The 62 MiB is the whole slab across ten layers and includes data outside the factor scan, not 62 MiB per scan. 62 MiB / 512 GB/s = 0.127 ms as a one-read **hypothetical byte lower bound**, not an observed saving. Pair-sharing must preserve independent causal `visible`, delta and softmax states; benchmark actual bandwidth and correctness.

## Occupancy and refill

Full-C counts exclude the first output token and stop at first retirement (`score.py:51-65,97-108`); they do not measure total emitted tokens. In B8 cold, first-retire→last-retire is 2.052 s versus warm 1.348 s; one cold request retires much earlier. This correlates with cold Full-C emission 77.01% versus warm 88.28%, but does not independently identify why the 276.823 versus 309.371 tok/s differs: the denominators and cohorts differ and workload/row widths matter. Do not equate 32.548 tok/s to a single kernel. A4 first→last retirement is 2.118 s, lowering full fraction to 82.63%.

Cold B4 queued copy E2E 24.0764 vs 26 tok/s over 2048 tokens means 85.061 s vs at most 78.769 s, a 6.292 s required reduction. Request 7 waits 39.810 s submit→BADM; the worst token gap is 27.631 s. This maximum is specifically request 0's first T at send+9.052 s to its first BT at +36.682 s; BADM0 occurs +35.853 s and last initial BADM +35.923 s, so 26.801 s of the gap precedes BADM0 and must not be attributed to later refill. An independent short 8-token traced run records first T +9.295, BADM0 +36.317, BT +37.326, gap 28.030 s; it is not the 256-token throughput benchmark. Nocopy request wait reaches 45.754 s. `main.cpp:1211-1233` services active decoding for about half of each prompt piece's elapsed time, and `:1580-1630` reads a new prompt through seq 0 while existing slots are active; this mechanism can create coupled prefill/latency pressure, but the precise causal share needs per-piece timestamping. Fair chunked prefill and earlier refill are potential design levers only if exact request, cancellation and outputs remain intact; no guaranteed saving is inferred.

## New HIP+kernel diagnostics (instrumented, not canonical rates)

Four short captures on the same image, 16 generation tokens, completed under the lock: `k047-evidence/live/{A-all4-c8-revisedprofilemasked,A-all4-c8-revisedprofilenocopymasked,B-all4-c8-preloadprofilemasked,B-all4-c8-preloadprofilenocopymasked}`. The copied driver clears HERD/STRATA before deliberately selecting the same features and uses the K-046 prompts; API and kernel CSV timestamps and extraction scripts are retained in `k047-evidence/`. These are separately instrumented samples, not the original benchmark, and concurrent activities must not be added as exclusive wall costs.

A8 traced admission is 16.239 s copy / 16.417 s no (versus unprofiled 15.692/15.807 s). On copy, GPU totals include 9920 i8m<8,8> dispatches 4.235 s, 3328 i8m<18,8> 2.203 s, and 3600 Leap WY state 1.132 s. HIP `hipEventSynchronize` took 9.539 s summed over 1281 calls and overlaps GPU execution; it is not additional time. See `admission-summary.log` for full tables and nocopy.

Warm B8 traced BADM→BT is 2044.870 ms copy / 1228.139 ms no, so this trace perturbs the 1290.833 ms unprofiled copy substantially. Copy GPU sums: Rayleigh-Ritz 431.559 ms/320 calls, EB accumulate 259.824 ms/320, EB tile stats 242.472 ms/160, Cholesky 202.947 ms/1280, Gram moments 196.036 ms/3520; HIP sums: 376.313 ms/17042 launches, 144.554 ms/360 unmaps and 172.711 ms/360 releases. These events overlap across four streams/CPU and cannot form an additive wall bridge (`seal-summary.log`). `hachi_attention.hip:4370-4448` stages analyze, select and project for the cohort before/around per-slot retirement. Exact uninstrumented phase latencies remain unmeasured.

## File-disjoint candidate execution partition (not yet a validated dispatch plan)

| Owner | Exclusively owned implementation files | Existing target / next measurement | Budget boundary, not a promised saving |
|---|---|---|---|
| grouped-moe | `features/grouped-moe/src/seams.cpp`, `src/grouped.hip`, `src/decode.hip` and that module's tests | `Engine::lin_pair` rejects Q8 pair above eight rows (`engine.cpp:4621-4645`); existing grouped `lin_raw` seam handles wide singles, not the pair decision. A new wide pair replacement needs one uniquely owned existing-or-new seam and a 55-target collision inventory before dispatch. Include prompt GEMM investigation. | 11.48–14.30 µs per eligible pair in isolated microbench; live count is unmeasured. B8 Q8 6.192 ms + tiled 6.749 ms + FP32 0.473 ms are separate family timings, not guaranteed removable. |
| turboquant-kv | `features/turboquant-kv/src/hachi_attention.hip`, `src/seams.cpp`, `src/vmm_kv_plane.hip` and module tests | Pair anchor/bonus factor traversal with independent causal visibility; profile cohort analysis, selection, projection, VMM and bounded tail mapping. Reuse existing hook targets rather than doubling them. | B8 Hachi scan+merge 3.392 ms/round; full deletion is only an impossible extreme ceiling, not the achievable saving. One extra slab exceeds measured B8 peak headroom. |
| leapquant-v3 | `features/leapquant-v3/src/gdn_leap.hip`, `src/seams.cpp` and module tests | Optimize verify preparation, slice, keep while retaining exact journal semantics and current seams (`gdn_leap.hip:1083-1304,1760-1812`). | B8 copy verify 2.156 ms/round, named keep 0.102 ms, inclusive family time is not a forecast of savings. |
| batch-copy-draft | `features/batch-copy-draft/src/decode.cpp`, `src/seams.cpp` and module tests | Characterize graph-hit CPU/runtime gaps and cold miss cost; bounded refill scheduling at existing serve seam, no token/EOS shortcuts. Confirm whether upstream `between` callback can actually be adjusted through owned seams before promising a fix. | B8 inner copy-minus-no marker gap 2.875 ms/round; cold B4 requires 6.292 s E2E reduction, neither value is assigned entirely to this owner. |

These file sets are disjoint, but touching an already-owned seam is safe only within that owning module. K-048 now establishes entry-address noncollision for `Engine::lin_pair`; this does **not** prove Dobby patchability, ABI compatibility, achievable budgets, admission coverage, or combined speedups. Stage each implementation only after the remaining capture/shape evidence, then test exact correctness, native EOS, physical memory and the complete locked target set; no accounting credit for adding overlapping savings.

## K-048 continuation — verified trace inventory and boundaries

### GPU marker sub-brackets (instrumented hit samples)

Reanalysis `k047-evidence/k048-analysis.py` selects the same 80-normalization marker-to-marker windows as `timeline-union.py`, excluding graph-instantiation windows. It uses first and last **non-final-marker** kernel as the GPU-work envelope, unions intersecting kernels, and retains the final likeliest marker in post. Times are mean ms/window, not uninstrumented round latencies. **This is a marker/kernel-envelope proxy, not a proof of actual graph-launch start/end:** `features/batch-copy-draft/src/decode.cpp:173-201` issues two `copy2`s before `step_replay`, and the final likeliest is in the captured work. Actual first graph-node identity is not established by this classification. The first column is therefore not a measured pure host time and post is not exclusively host/copy/sync.

| cohort | hit n | pre | envelope | busy union | envelope gap | post | wall | HIP API union (overlaps GPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A8 copy | 7 | .008651 | 24.054035 | 17.760699 | 6.293336 | .056886 | 24.119572 | 1.821338 |
| A8 no | 14 | .008511 | 21.189150 | 15.916272 | 5.272878 | .055626 | 21.253287 | 1.305427 |
| warm B8 copy | 8 | .008590 | 26.862061 | 20.146119 | 6.715943 | .057590 | 26.928241 | 2.462627 |
| warm B8 no | 14 | .008551 | 23.336670 | 17.680723 | 5.655947 | .056151 | 23.401373 | 1.817411 |

Pre + busy + gap + post = wall, rounding aside; HIP union is not additive. The prior GPU/no-GPU/HIP-exclusive table remains the appropriate non-overlapping HIP classification. `perf_event_paranoid=4`; no OS scheduler data is inferred, and privileged scheduler tracing is out of scope.

### Correlated graph-node sub-brackets

`k048-graph.py` matches each hit window's unique `hipGraphLaunch` correlation ID to kernel dispatch correlation IDs. All selected windows have exactly one launch and correlated nodes (no exclusions). First/last refer specifically to **GPU kernel nodes** carrying that ID; pre includes CPU, non-graph work, launch and queuing, not pure host execution. A device memcpy or other non-kernel graph node is not in the kernel CSV, so the kernel busy union and its complement do not prove whole-device idleness. The last graph kernel is the likeliest marker defining window end; post is consequently identically zero by construction, not evidence that output copy/synchronization has zero cost. Units are mean ms/window.

| cohort | n | marker→first graph kernel | first→last graph kernel | graph-kernel union | within-envelope complement | last kernel→marker | wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| A8 copy | 7 | 1.673231 | 22.446340 | 17.686144 | 4.760196 | 0 | 24.119572 |
| A8 no | 14 | 1.052017 | 20.201270 | 15.943592 | 4.257678 | 0 | 21.253287 |
| B8 copy | 8 | 2.006821 | 24.921420 | 20.098268 | 4.823152 | 0 | 26.928241 |
| B8 no | 14 | 1.371170 | 22.030203 | 17.710542 | 4.319660 | 0 | 23.401373 |

### GPU hardware counters: successful short capture and capacity limit

`rocprofv3 -L` on gfx1030 lists `GL2C_EA_RDREQ_{32,64,96,128}B_sum`, `GL2C_MC_RDREQ_sum`, `GL2C_HIT_sum` and `GL2C_MISS_sum`; its `FETCH_SIZE` definition is the weighted request-byte sum. The initial six-counter Hachi collection failed after warm B8 preload for **both** copy and nocopy at `rocprofiler_create_counter_config`: **`Could not construct profile cfg failed with error code 38: Request exceeds the capabilities of the hardware to collect`** (`live/B-all4-c8-preloadpmcmasked/stderr.log` and `live/B-all4-c8-preloadpmcnocopymasked/stderr.log`). This was a counter-set capacity error, not a Linux CAP_PERFMON error.

A three-counter retry, filtered to `hc_scan_slots`, completed both canonical-image warm B8 arms under the lock (8 generated tokens, 8 admissions and retirements, exit 0; `k048-pmc-small-run.log` and `live/B-all4-c8-preloadpmcsmall*/`):

| arm | scan dispatches | GL2C/EA read requests | GL2C hits | GL2C misses | hits/(hits+misses) |
|---|---:|---:|---:|---:|---:|
| copy | 70 | 59,080,896 | 20,483,841 | 38,412,133 | 34.7797% |
| nocopy | 70 | 55,222,441 | 19,108,989 | 35,891,467 | 34.7433% |

`GL2C_MC_RDREQ` counts mixed 32/64/128-byte read requests; it is not bytes and the hit/miss metric includes uncached reads as misses. Counters aggregate the **entire scan kernel**, not uniquely shared factors or anchor/bonus reads; samples have different graph shapes/rows and cannot establish duplicate physical reads or realizable savings. Instrumentation is not an unprofiled throughput measurement. CSVs retain per-dispatch values and timestamps. Do not equate request counts to a fixed-size physical DRAM-byte total or claim a bandwidth saving.

### Exact live seam inventory and wide shape limitations

`k048-seams.log` contains all 55 seam names, exact binary-relative offsets, and demangled symbols. Each runtime address from the existing `HERD_SEAM_TRACE=1` B8 trace was rebased using `native_mmvq_pair`, then matched to an exact `nm -anC` address: 55/55 resolve, 55 distinct addresses. `Engine::lin_pair` resolves at `0x14ab0f0`, distinct from all 55; `Engine::lin_raw` is already owned by grouped-moe, as is `native_mmvq_pair`. A wide pair can only be proposed at the unused lin_pair entry with original fallback and proper ABI/semantic checks, not hooked again at either existing entry. Distinct entry address alone does not establish Dobby prologue patchability or correctness.

K-046's `wide-shapes.log` counts grouped **kernel dispatches**, not lin_pair calls: exact aggregate `(R, count)` for A8 copy is (8,805), (9,2981), (10,542), (11,271); B8 warm copy (8,322), (9,1626), (10,542), (11,1355), (13,271). The full shape tuples are retained in that log. The trace does not disclose paired input pointers, types, scaling, packed status, or `xq`, so no exact eligible-pair count or live microbench payoff follows. `engine.cpp:4621-4645` rejects n>8 on the old pair path; grouped `lin_raw` separately intercepts wide singles. Wide pair feasibility remains conditional rather than measured.

### Admission, seal and source limitations

`k048-analysis.py` clips to reader-observed wall endpoints and uses interval union: exclusive GPU-only / VMM-HIP-only / intersection / neither. For A8 copy traced send→last BADM 16,238.758 ms: 13,854.451 / 250.996 / 54.784 / 2,078.527 ms. A8 no 16,417.085: 13,959.677 / 267.147 / 53.159 / 2,137.103 ms. Warm B8 copy traced last BADM→first BT 2,044.870: 725.233 / 429.138 / 0.000 / 890.499 ms. VMM covers `hipMemMap`, `hipMemUnmap`, `hipMemCreate`, `hipMemRelease`, `hipMemSetAccess`; neither includes all non-VMM host/API activity, queue delays, and scheduler effects. These are **traced samples**, not an exact decomposition of the separate 15.692 s A8 admission and 1,290.833 ms warm B8 stall. Reader timestamp errors and instrumentation perturbation apply; concurrent GPU and VMM are not summed twice. Existing seal source already uses four analysis streams. Untraced arithmetic is not a phase measurement.

### Per-request cold/full and refill

`k048-slots.log` lists every request's exact send / first T / BADM / first BT / BDONE timestamp in seconds relative to cohort send for A4, cold B4/6/8, warm B8 and both cold queued B4 arms, plus full-window emitted BT counts. Initial requests share the driver's batch `send_ns`; requests 4–7 have separately recorded `submitted_ns`. Reader-observed timestamps are not exact source execution boundaries. A4 per-slot full-window counts 388,351,439,511 (of 511 each); cold B4 183,212,173,255 (of 255 each); cold B6 168,191,158,228,255,185; cold B8 168,191,158,228,255,185,216,170. Thus the first retirement truncates the all-active Full-C numerator even though every fixed-budget request eventually emits its complete generation. Full fractions and rate floors are distinct locked gates.

Times below are seconds after the first group send; each tuple is `send / first T / BADM / first BT / BDONE`. Request indices are ordered from zero; all figures retain the log's microsecond resolution. Full raw values and counts for every listed cohort are in `k048-slots.log`.

| Cohort | Per-request tuples |
|---|---|
| A4 | 0: 0/2.278686/7.968099/8.187539/15.154410; 1: 0/7.998258/8.003890/8.187601/15.665628; 2: 0/8.005917/8.011496/8.187617/14.136163; 3: 0/8.014638/8.019572/8.187627/13.547449 |
| cold B4 | 0: 0/8.998448/35.586983/36.361092/40.212617; 1: 0/35.625473/35.633799/36.361227/40.018228; 2: 0/35.637615/35.645662/36.361264/40.315238; 3: 0/35.649392/35.657613/36.361281/39.288837 |
| cold B6 | 0: 0/9.077821/53.509851/54.606343/59.415915; 1: 0/53.552181/53.562272/54.606564/59.195623; 2: 0/53.566263/53.575662/54.606582/59.522045; 3: 0/53.579426/53.588803/54.606593/58.381975; 4: 0/53.592566/53.601804/54.606604/58.038593; 5: 0/53.605585/53.614872/54.606616/59.253694 |
| cold B8 | 0: 0/9.091472/71.354669/72.793439/78.985204; 1: 0/71.401727/71.412889/72.793499/78.706226; 2: 0/71.416872/71.427324/72.793515/79.118088; 3: 0/71.431087/71.441865/72.793527/77.647956; 4: 0/71.445362/71.456007/72.793538/77.174510; 5: 0/71.459768/71.470382/72.793694/78.788988; 6: 0/71.474219/71.484798/72.793713/77.838498; 7: 0/71.488907/71.499413/72.793725/79.226667 |
| queued B4 copy | 0: 0/9.051925/35.852804/36.682443/42.492839; 1: 0/35.890602/35.898839/36.682501/41.799972; 2: 0/35.902712/35.910844/36.682520/43.110193; 3: 0/35.914657/35.922718/36.682653/39.614711; 4: 39.614822/49.384156/49.435177/50.050087/56.021551; 5: 41.800069/60.149504/60.209701/60.822227/69.366223; 6: 42.492986/71.829716/71.900560/72.523434/78.726480; 7: 43.110360/82.844506/82.920268/83.095512/85.062421 |
| queued B4 no | 0: 0/8.979954/35.620952/36.257461/40.354562; 1: 0/35.665990/35.674693/36.257523/40.354587; 2: 0/35.678798/35.687618/36.258301/40.354605; 3: 0/35.691574/35.699784/36.258337/40.354639; 4: 40.354724/49.157474/49.205173/49.820199/59.344161; 5: 40.358868/61.236721/61.288281/61.947605/71.520811; 6: 40.370935/73.398373/73.515446/74.129699/84.030841; 7: 40.382980/86.085606/86.137242/86.304202/89.805331 |

Cold B8 slot 4 retires at +77.174510 s versus warm B8 slot 4 +6.073571 s; first-T/BADM times, request-specific token streams, full-window cohort and denominators differ, so the 32.548 tok/s Full-C difference cannot be causally assigned to any one seam. For queued B4, last request submits +43.110360, first T +82.844506, BADM +82.920268, first BT +83.095512, BDONE +85.062421 s; submit→BADM 39.809908 s. Nocopy request 7 submits +40.382980, BADM +86.137242, wait 45.754262 s. `main.cpp:1211-1233` services decoding only between pieces for roughly half the preceding prompt-piece time, while `:1580-1630` drives prompt generation and co-read. These explain serialized admission plus decode competition, not a measured individual scheduling-cause split. A scheduling change must respect prefill progress, parity, native EOS, fairness and all full/post/admission/E2E gates; whether the owned serve seam can safely change this behavior is unproven.

### Ownership proof and dispatch limits

The existing seam inventory supports this **candidate**, not an implementation-ready card partition: grouped-moe owns `Engine::lin_raw`, `native_mmvq_pair`, `Engine::moe_card`, `Qwen35::moe_shared` and the unused proposed `Engine::lin_pair`; turboquant-kv owns `Engine::step`, `Engine::vmm_map`, `Engine::vmm_settle`, `Qwen35::attn_rows` and related Hachi hooks; leapquant-v3 owns `Qwen35::gdn`, `Qwen35::gdn_block_pass` and `Qwen35::save_layer`; batch-copy-draft owns `serve`, `serve`'s step lambda, `Session::generate`, and its graph/decode code. Every named existing hook resolves in `k048-seams.log` to one owner and a distinct entry, while lin_pair is absent. Separate file sets are listed above. Device functions `hc_scan_slots`, `leap_gdn_verify_layer` and `leap_gdn_verify_keep` are implementation work, not new Dobby registrations. Proposed edits must stay within the relevant owner's existing modules/tests; preserve causal rows, journal state, bit-exact/native-EOS semantics, 16000 MiB cap, graph and residency invariants. Existing measured family times are ceilings for the measured instrumented cohorts only, not budget commitments, independent savings, or proofs of gate closure.

Crucially `batch-copy-draft/src/seams.cpp:313-325` calls `original_serve`; upstream's `between` callback remains inside that function. Current evidence does not establish a safe control path to change its scheduling, and no collision-free scheduling hook or measured achievable cold-B/refill improvement has been demonstrated. Do not dispatch a card promising that behavior until a safe mechanism is established. Likewise lin_pair is entry-address collision-free but has not been Dobby-patch or live-eligibility tested. The partition cannot honestly be presented as verified implementation-ready.

## Work remaining / no fabricated attribution

The available evidence now includes Hachi scan GL2C read-request and hit/miss counts, but not physical byte totals or isolated duplicate-factor traffic. It does not establish exact HIP API/host/scheduler attribution, an exact uninstrumented seal phase decomposition, per-family admission cost, pair-eligible call counts, or a verified file-disjoint implementation-ready plan. Existing traces omit necessary argument/control information; inventing it would violate the guard. The above remains a partial evidence-led audit, not completion of K-048.
