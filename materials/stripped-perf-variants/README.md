# Stripped Performance Variants Archive (`PolyStrataHerd`)

Verbatim, self-contained, build-isolated archive of every disadvantageous, regressed, superseded,
retired, and hardware-hazard optimization branch stripped during the single-branch production
consolidation of `PolyStrataHerd`.

- **Repository**: `PolyStrataHerd` (`main`)
- **Baseline Commit**: `d0daea4`
- **Pinned Upstream Submodule (`third_party/upstream`)**: `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3` (untouched)
- **Build Isolation**: Zero production `CMakeLists.txt`, `#include`, `target_sources`, or Python
  imports reference `materials/`. `tools/verify_modules.py` explicitly excludes `materials` via
  `SKIP_DIRS`.
- **Machine-Readable Provenance**: See [`manifest.json`](./manifest.json) for SHA256 hashes,
  byte/line counts, original file locations, adjudication verdicts, target defaults, and
  per-switch archive mappings.

## Summary of Adjudication

| Metric | Count |
| --- | ---: |
| Total audited production env vars | 559 |
| Collapsed into single-branch production defaults | 446 |
| Retained runtime / functional / diagnostic switches | 113 |
| Retired whole source/header files archived (`whole-files/`) | 12 |
| Verbatim inline variant bundles archived (`inline-variants/`) | 6 |
| Switch-coupled unwired tests archived (`retired-tests/`) | 505 |
| Archive coverage of collapsed env vars | `446/446` |

### Adjudication Action Breakdown

| Action | Count | Meaning |
| --- | ---: | --- |
| `STRIP_LOSER_OFF` | 233 | Loser/regressed/falsified/retired opt-in branch stripped and archived; winning OFF path kept. |
| `MAKE_UNCONDITIONAL_ON` | 128 | Verified dominant ON optimization folded unconditionally; fallback branch archived. |
| `KEEP_REGIME_CONFIG` | 45 | Retained workload/precision/memory-regime configuration switch (routed through `<herd/env.hpp>` where core-linked). |
| `BACKEND_SPLIT_DEFAULT` | 44 | Compile-time backend split (`#if defined(__MUSA_BUILD__)` / `#if defined(STRATA_USE_HIP)`) with zero runtime `getenv`. |
| `KEEP_FUNCTIONAL_CONFIG` | 35 | Retained topology/runtime/feature-enablement configuration switch. |
| `KEEP_DIAG_TRACE` | 33 | Retained diagnostic, tracing, profiling, or logit-dump switch. |
| `MAKE_UNCONDITIONAL_VAL` | 25 | Verified optimal numeric constant locked directly in code; env parser archived. |
| `CASCADE_STRIP_OFF` | 15 | Child knob/diagnostic of a stripped parent subsystem removed alongside its parent. |
| `CONSOLIDATE_ALIAS` | 1 | Deprecated alias (`HERD_HACHI_EB_RATIO`) consolidated onto its canonical name (`HERD_HACHI_EB_KEEP`). |

## Directory Layout

```text
materials/stripped-perf-variants/
├── README.md                 # This provenance guide
├── manifest.json             # Complete SHA256 + per-switch provenance ledger
├── whole-files/              # 12 retired whole source/header files (verbatim copies)
│   ├── grouped-moe/          # DFlash-2, legacy Wave E TP2, MTP top2 tree, CDM graph
│   ├── leapquant-v3/         # Retired 8-thread GDN head32 prototype
│   └── turboquant-kv/        # Retired softopt, SAW K6V2, QSA sibling tree, QSA compress
├── inline-variants/          # 6 verbatim .inc bundles of stripped inline branches & dead kernels
│   ├── aux/
│   ├── grouped-moe/
│   ├── leapquant-v3/
│   └── turboquant-kv/
└── retired-tests/            # 505 switch-coupled unwired historical wave tests
```

## Archived Whole Files (`whole-files/`)

| Original Path | Archive Path | Bytes | Lines | SHA256 (prefix) | Reason |
| --- | --- | ---: | ---: | --- | --- |
| `features/grouped-moe/src/imma_mtp_top2_tree.hpp` | `materials/stripped-perf-variants/whole-files/grouped-moe/imma_mtp_top2_tree.hpp` | 7,874 | 222 | `b34e78eed26544dc` | Retired Campaign 3 MTP top-2 tree speculation prototype (falsified / default OFF). |
| `features/grouped-moe/src/musa_cdm_graph.hpp` | `materials/stripped-perf-variants/whole-files/grouped-moe/musa_cdm_graph.hpp` | 2,981 | 81 | `0cc1dbf957e43c54` | Retired CDM dual-queue / graph copy overlap prototype (default OFF). |
| `features/grouped-moe/src/musa_fast_dflash2.hip` | `materials/stripped-perf-variants/whole-files/grouped-moe/musa_fast_dflash2.hip` | 233,573 | 5,356 | `7b5f990e53f39eec` | Retired DFlash-2 draft architecture (X69: 24.5% vs 39.1% native MTP); superseded by native MTP. |
| `features/grouped-moe/src/musa_fast_dflash2.hpp` | `materials/stripped-perf-variants/whole-files/grouped-moe/musa_fast_dflash2.hpp` | 8,662 | 238 | `2495f206e1c28611` | Header for retired DFlash-2 draft architecture (superseded by native MTP). |
| `features/grouped-moe/src/musa_tp2.hip` | `materials/stripped-perf-variants/whole-files/grouped-moe/musa_tp2.hip` | 73,723 | 1,644 | `86b7deb5244b7a6e` | Retired legacy Wave E MUSA TP2 path; superseded by symmetric PP=2 Tik-Tok (musa_sym_pp.hip). |
| `features/grouped-moe/src/musa_tp2.hpp` | `materials/stripped-perf-variants/whole-files/grouped-moe/musa_tp2.hpp` | 8,483 | 158 | `9c54608acbf7a93f` | Header for retired legacy Wave E MUSA TP2 path. |
| `features/leapquant-v3/src/gdn_head32_8t.cuh` | `materials/stripped-perf-variants/whole-files/leapquant-v3/gdn_head32_8t.cuh` | 6,022 | 148 | `93b6951c45d57157` | Retired 8-thread GDN head32 kernel prototype (regressed vs 32T/64T/staged production paths). |
| `features/turboquant-kv/src/qsa_compress.hip` | `materials/stripped-perf-variants/whole-files/turboquant-kv/qsa_compress.hip` | 106,362 | 2,834 | `9d2708abe0d2612a` | Retired row-preserving QSA idx_pool (scb/q8/q4/hybrid) and KV (scb_q8/scb_q4) compression kernels (empirically regressed on 2x MTT S80 PP=2 Qwen4-35B-A3B vs native MUSA tiled QSA scorer + SAW4k4v + MUSA graphs). |
| `features/turboquant-kv/include/qsa_compress_gpu.hpp` | `materials/stripped-perf-variants/whole-files/turboquant-kv/qsa_compress_gpu.hpp` | 4,597 | 211 | `5411e2c45703549a` | Retired row-preserving QSA idx_pool/KV compression header (empirically regressed on 2x MTT S80 PP=2 Qwen4-35B-A3B: idx -10.5%..-21.1% prefill / -7.7%..-22.4% decode; kv 4.25x-5.07x slower and +12..+14 MiB peak VRAM). |
| `features/turboquant-kv/include/qsa_sibling_tree.hpp` | `materials/stripped-perf-variants/whole-files/turboquant-kv/qsa_sibling_tree.hpp` | 3,210 | 90 | `2035ff943ce42936` | Retired Campaign 3 QSA sibling-tree speculation attention header (default OFF). |
| `features/turboquant-kv/include/saw_k6v2_plane.hpp` | `materials/stripped-perf-variants/whole-files/turboquant-kv/saw_k6v2_plane.hpp` | 8,016 | 190 | `a6bbdb398b20f56c` | Retired experimental SAW K6V2 KV plane variant (superseded by SAW4 K4V4). |
| `features/turboquant-kv/include/softopt_proto_kernels.hpp` | `materials/stripped-perf-variants/whole-files/turboquant-kv/softopt_proto_kernels.hpp` | 33,434 | 796 | `3d1c028e5092340e` | Retired soft-optimization prototype KV attention kernels (default OFF). |

## Archived Inline Variant Bundles (`inline-variants/`)

Each `.inc` file preserves stripped env parsers, dead kernels, and retired inline branches verbatim
under `// === <VAR_NAME> (<ACTION>, <ORIGINAL_PATH>:<LINE>) ===` markers.

| Archive Path | Feature | Markers | Collapsed Vars | Lines | Bytes | SHA256 (prefix) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `materials/stripped-perf-variants/inline-variants/aux/aux_stripped_variants.inc` | `aux` | 5 | 5 | 108 | 4,574 | `07f4479e3c17198b` |
| `materials/stripped-perf-variants/inline-variants/grouped-moe/imma_repack_stripped_variants.inc` | `grouped-moe` | 121 | 104 | 2,748 | 151,793 | `6d959000eadd7427` |
| `materials/stripped-perf-variants/inline-variants/grouped-moe/imma_u4_and_asym_stripped_variants.inc` | `grouped-moe` | 129 | 116 | 3,466 | 172,716 | `53b9ce1d25c628ae` |
| `materials/stripped-perf-variants/inline-variants/grouped-moe/seams_and_sym_stripped_variants.inc` | `grouped-moe` | 199 | 143 | 11,460 | 570,182 | `538b8e1deae36b83` |
| `materials/stripped-perf-variants/inline-variants/leapquant-v3/leapquant_stripped_variants.inc` | `leapquant-v3` | 60 | 35 | 4,523 | 214,353 | `b4dd7c2cdfbc17df` |
| `materials/stripped-perf-variants/inline-variants/turboquant-kv/turboquant_stripped_variants.inc` | `turboquant-kv` | 52 | 40 | 4,009 | 208,584 | `cac0b02d0e360c5a` |

## Retired Unwired Wave Tests (`retired-tests/`)

| Feature | Archived Tests |
| --- | ---: |
| `batch-copy-draft` | 2 |
| `grouped-moe` | 363 |
| `leapquant-v3` | 56 |
| `turboquant-kv` | 84 |
| **Total** | **505** |

## Critical Hardware-Hazard & Regression Warnings

Do **not** blindly re-enable archived paths without verifying the hardware/accuracy constraints
recorded in `manifest.json`:

1. **`HERD_MUSA_GDN_VSPLIT_WO` (MUSA mp_21 Hardware Hang Hazard)**:
   Archived in `inline-variants/leapquant-v3/leapquant_stripped_variants.inc` with explicit hazard
   banners. Setting `V2=64x512T` triggers a 512T 27-barrier hardware hang on MTT S80 (`mp_21`).
   Production `features/` contains zero references to this switch.
2. **`HERD_MUSA_WO_PERHEAD128` (Wrong-Default-ON Regression on MUSA)**:
   Previously defaulted ON on MUSA despite measured regressions; folded to `false` on MUSA while
   preserving the verified HIP `perhead128` path under `#if defined(STRATA_USE_HIP)`.
3. **`HERD_MUSA_B2_SUFFIX_MTP` & `HERD_MUSA_ROUTER_128CTA` (Multi-Value / Wrong-Default Traps)**:
   `HERD_MUSA_B2_SUFFIX_MTP` folded OFF per X101 SOTA; `HERD_MUSA_ROUTER_128CTA` locked to
   compile-time `2` (prequantized mode; mode `1` was falsified) under `__MUSA_BUILD__` and `0`
   under HIP.
4. **Retired Subsystems (`musa_fast_dflash2.*`, `musa_tp2.*`, `imma_mtp_top2_tree.hpp`, `qsa_sibling_tree.hpp`)**:
   DFlash-2 (24.5% vs 39.1% native MTP acceptance in X69), legacy Wave E TP2 (superseded by
   symmetric PP=2 Tik-Tok), and Campaign 3 sibling-tree/top2-tree prototypes are archived whole.
5. **Retired Option B2 Segmented HACHI, `HERD_QWEN4_VMM_PROD`, & Row-Preserving QSA Compression (`qsa_compress_gpu.hpp`, `qsa_compress.hip`, `HERD_HACHI_{AGGRESSIVE,PREFILL_SEGMENT,PREFILL_TAIL}`, `HERD_QWEN4_VMM_PROD`, `HERD_QSA_COMPRESS_*`)**:
   Empirical 2× MTT S80 PP=2 `Qwen4-35B-A3B` (20K/32K) and S80 GPU 0 16K HACHI benchmarks showed:
   - `HERD_QSA_COMPRESS_IDX` (scb/q8/q4/hybrid) regressed prefill `-10.5%` to `-21.1%` and `w=1` decode `-7.7%` to `-22.4%` by bypassing native tiled MUSA QSA scoring.
   - `HERD_QSA_COMPRESS_KV` (scb_q8/scb_q4) regressed prefill `4.25×`–`4.94×` (host SVD) and decode `3.06×`–`5.07×` (breaking MUSA graphs) while increasing peak GPU0 VRAM `+12..+14 MiB`.
   - `HERD_QWEN4_VMM_PROD=1` alone added `-0.8%` to `-2.0%` prefill overhead with `0 MiB` VRAM savings.
   - `HERD_HACHI_PREFILL_SEGMENT` (`seg2x8k`) regressed decode `39.7×`–`56.0×` (`34.9 ms` vs `0.62 ms` monolithic) and prefill partial eval (`1,974.7 ms/chunk/layer`), and `HERD_HACHI_AGGRESSIVE` (`eb=0.10`) dropped cosine `-0.148` for `0.8%` decode gain. The winning branchless rank-32 kernels (`hachi_decode_{skinny,batched}_factor_r32`, `1.44×` faster decode / `2.06×` faster seal at `r32/r32`) remain active automatically via retained `HERD_HACHI_RANK=32`.

## Recovery & Inspection Guidance

- To locate every archived artifact for a historical env var `<VAR>`, query `manifest.json`:
  ```bash
  jq --arg v '<VAR>' '.collapsed_switches[] | select(.env_var == $v)' materials/stripped-perf-variants/manifest.json
  ```
- To verify archive integrity against recorded SHA256 digests:
  ```bash
  python3 -c 'import hashlib, json, pathlib; m = json.load(open("materials/stripped-perf-variants/manifest.json")); items = m["whole_files"] + m["inline_bundles"] + m["retired_tests"]; assert all(hashlib.sha256(pathlib.Path(x["archive_path"]).read_bytes()).hexdigest() == x["sha256"] for x in items); print(f"OK: {len(items)} archive files verified")'
  ```

## Retained Production Environment Switches (`113` total)

Retained core-linked env parsers are consolidated onto `features/core/include/herd/env.hpp`
(`herd::parse_strict_{01,int}_{env,getenv}`, `herd::env_{flag_01,int,float,str}`, and canonical
cross-file accessors `seam_trace_enabled()`, `debug_trace_enabled()`, `dspark_trace_enabled()`,
`hachi_min_keys_env()`, `rocm_sym_{tp2,tp3,pp}_enabled_env()`).

### `KEEP_FUNCTIONAL_CONFIG` (35)

`HERD_GROUPED_MOE_INKLING_PREFILL_ONLY`, `HERD_MODULES`, `HERD_MUSA_DENSE_M2_MIN_N`, `HERD_MUSA_DRAFT_VOCAB_K`, `HERD_MUSA_DRAFT_VOCAB_MAP`, `HERD_MUSA_GRAPH_MIN_FREE_MIB`, `HERD_MUSA_GR_FAST_MIN_ROWS`, `HERD_MUSA_MIXED_PREQ_MIN_ROWS`, `HERD_MUSA_MTP_CONF_MIN_PROB`, `HERD_MUSA_QSA_DIRECT_MAX_KEYS`, `HERD_MUSA_QSA_SPLIT_STEP`, `HERD_MUSA_SYM_GRAPH_CAP`, `HERD_MUSA_SYM_TIKTOK_BURST`, `HERD_MUSA_U4_DIRECT_M4_MIN`, `HERD_MUSA_U4_RESERVE_MIB`, `HERD_MUSA_WO_PREQ_MIN_ROWS`, `HERD_NO_AUTOLOAD`, `HERD_ROCM_SYM_PP`, `HERD_ROCM_SYM_TP2`, `HERD_ROCM_SYM_TP3`, `HERD_ROCM_U4_RESERVE_MIB`, `HERD_STABLE_CHECKPOINT`, `HERD_YARN_BETA_FAST`, `HERD_YARN_BETA_SLOW`, `HERD_YARN_EXT_FACTOR`, `HERD_YARN_FACTOR`, `HERD_YARN_FREQ_BASE`, `HERD_YARN_MSCALE`, `HERD_YARN_N_ROT`, `HERD_YARN_ORIG_CTX`, `STRATA_BATCH_MTP`, `STRATA_EXP_MODE`, `STRATA_KV_INT8`, `STRATA_SM75_EXP`, `STRATA_VIT_MARLIN`

### `KEEP_REGIME_CONFIG` (45)

`HERD_BFLA`, `HERD_BFLA_DENSE_PCT`, `HERD_BFLA_MIN_KEYS`, `HERD_BFLA_RATIO`, `HERD_BFLA_RECENT`, `HERD_BFLA_SINK`, `HERD_BFLA_TAIL`, `HERD_DSPARK_PARTIAL`, `HERD_HACHI`, `HERD_HACHI_AUTO_ROUTE`, `HERD_HACHI_EB_HEAD`, `HERD_HACHI_EB_KEEP`, `HERD_HACHI_MIN_KEYS`, `HERD_HACHI_RANK`, `HERD_HACHI_RANK_K`, `HERD_HACHI_RANK_V`, `HERD_HACHI_RECENT`, `HERD_HACHI_SCB_HEAD`, `HERD_HACHI_SINK`, `HERD_INKLING_FP16_VISITS`, `HERD_LEAP`, `HERD_LEAP_PREFILL_COMPACT`, `HERD_LEAP_RANK`, `HERD_LEAP_WINDOW`, `HERD_MUSA_B16_TRUE_R16`, `HERD_MUSA_IMMA_ALL_U4`, `HERD_MUSA_IMMA_EXPERTS`, `HERD_MUSA_IMMA_OUTPUT`, `HERD_MUSA_IMMA_ROUTER`, `HERD_MUSA_IMMA_SHEXP`, `HERD_MUSA_IMMA_U4_DENSE`, `HERD_MUSA_MTP_DRAFT`, `HERD_MUSA_QSA_FP16_KV`, `HERD_MUSA_SYM_PP_DRAFT`, `HERD_MUSA_SYM_TP2`, `HERD_MUSA_U3_EXPERTS`, `HERD_QWEN4_HACHI_VMM`, `HERD_ROCM_GDN_RAW_FP16`, `HERD_ROCM_IMMA_EXPERTS`, `HERD_ROCM_IMMA_REPACK`, `HERD_ROCM_QSA_FP16_KV`, `HERD_ROCM_SYM_TP3_P2P`, `HERD_ROCM_U3_EXPERTS`, `HERD_SAGE_HACHI_VMM`, `HERD_TQ_KV`

### `KEEP_DIAG_TRACE` (33)

`HERD_ALLOW_IMMA_WITH_DUMP`, `HERD_BATCH_COPY_GRAPH_TRACE`, `HERD_BATCH_COPY_TRACE`, `HERD_DEBUG`, `HERD_DSPARK_TRACE`, `HERD_MUSA_AUDIT_LMEM`, `HERD_MUSA_B2_TOP2_DIAG`, `HERD_MUSA_B2_TOP2_POS`, `HERD_MUSA_BGEN_PROF`, `HERD_MUSA_BGEN_TRACE`, `HERD_MUSA_LAYER_DUMP_POS`, `HERD_MUSA_MTP_TOPK_DIAG`, `HERD_MUSA_PACKED_HOST_PROF`, `HERD_MUSA_PROFILE_DRW2B`, `HERD_MUSA_PROFILE_GDN`, `HERD_MUSA_PROFILE_GDN_STEP`, `HERD_MUSA_PROFILE_GR`, `HERD_MUSA_PROFILE_GR_GRAPH`, `HERD_MUSA_PROFILE_QSA`, `HERD_MUSA_PROFILE_STAGE`, `HERD_MUSA_WIN_TRACE`, `HERD_RESIDENT_TRIM_TRACE`, `HERD_ROCM_TP3_DEBUG_AR_FP32`, `HERD_ROCM_TP3_GRAPH_LOG`, `HERD_ROCM_TP3_KL_CAUSAL_PROBE`, `HERD_ROCM_TP3_LOG_LAYER_HASH`, `HERD_ROCM_TP3_PP_WALL`, `HERD_ROCM_TP3_VERIFY_PROF`, `HERD_SEAM_TRACE`, `HERD_TP3_DUMP_LOGITS_PATH`, `HERD_TP3_PP_PROF`, `HERD_TURBOQUANT_DIAG_Q8`, `HERD_TURBOQUANT_DIAG_V`

## Pass 2 Wave 1 Archive Update

Archived 155 additional unwired historical `musa_wave_*`/`rocm_wave_*` tests (breakdown: `grouped-moe`: 104, `turboquant-kv`: 32, `leapquant-v3`: 19) while retaining CMake-wired tests, `tools/`-referenced tests (`musa_wave_cdm15d_u3_vgpr_red_test.py`), `5ec0cff` regression tests (`musa_wave_b2_qsa_contract_test.py`), and the 3 active `imma_gr_u4_asym` tests. Total `retired-tests/` entries: **502** (also cleaned 114 orphan `.pyc` files).

## Pass 3 Wave P3-4 Archive Update

Archived 3 additional unwired historical tests (`turboquant-kv/qsa_prefill_wide_0ulp_test.py`, `turboquant-kv/musa_saw4_wave7_audit_test.py`, `grouped-moe/musa_wave12_14_audit_test.py`). Total `retired-tests/` entries: **505** (`batch-copy-draft`: 2, `grouped-moe`: 363, `leapquant-v3`: 56, `turboquant-kv`: 84).
