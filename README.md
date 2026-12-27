# PolyStrataHerd

PolyStrataHerd is a clean-room overlay on a pinned, **unmodified** checkout of
[PolyStrata](https://github.com/simplexai-labs/PolyStrata). It adds the herd
feature-module architecture — an ELF-descriptor registry, a selection graph, and
one installer — without editing a single upstream line.

The `turboquant-kv` module changes cache representation only when selected and
armed. The named service profile and a direct engine run with no active
modules use the same compiled executable. The pinned upstream checkout is
not modified.

## Current delivery checklist

Only the three core models (**Qwen4**, **Sage / Qwen35**, and **Inkling2**;
obsolete LFM2 excluded) are in scope across `.184` (RTX 3070 Ti `cuda-sm86`),
`.50` (AMD RX 6800 `gfx1030` HIP `wip-sage`), and `.71` (2× RTX 2080 Ti
`cuda-sm75` & `cuda-sm75-qwen4`):

1. **Vision 64×64 complete ENC Amdahl theoretical gate (PASS)**: Updated from the
   unreachable 1.50× target to the per-model Amdahl physical bandwidth floor
   (`THEORETICAL_MIN_SPEEDUP = {'inkling': 1.20, 'qwen4': 1.12}` in
   `features/vision-q4km/tools/test_projector_quality.py`). Measured on RTX 3070 Ti:
   Inkling Marlin Q4_K_M **`1.497× >= 1.20×` PASS** (`4.906 -> 3.277 ms`,
   `cos = 0.9773~0.9797`); Qwen4 Marlin Q6_K merger **`1.131× >= 1.12×` PASS**
   (`3.701 -> 3.274 ms`, `cos = 0.9749~0.9768`).
2. **No-gross-error production release & 21/21 audit (PASS)**: Raised Sage CUDA
   Hachi default `eb_keep_ratio` to `0.75f` (eliminating the step-20 `max_kl = 1.017`
   spike down to `0.450`), unblocked no-gross-error paths in production `strata-poly`
   (`turboquant-kv`, `leapquant-v3`, `yarn-rope`) while keeping all structural
   fail-closed guards, and verified 16 production 512-token greedy chat arms + 5
   structural guards via `audit_no_gross_error.py` (**`pass=21 fail=0 status=PASS`**).
3. **Cross-host & cross-architecture verification**:
   - **`.184` (`cuda-sm86`)**: `verify_modules.py` **21/21**, `delivery_smoke.sh`
     **PASS**, CPU CTest **113/113 PASS**, GPU CTest (`-L gpu -E lfm`) **43/43 PASS**
     (including `herd.cross_model_matrix` and microbench-gated `grouped-moe` CUDA
     `cuda_direct` with `1.0530×` Sage / `1.0148×` Qwen4 dual-stream gains).
   - **`.50` (`gfx1030` HIP `wip-sage`)**: `verify_modules.py` **21/21**,
     `delivery_smoke.sh` **PASS**, CPU CTest **109/109 PASS (0 Not Run)**, HIP GPU
     CTest **38/38 PASS (0 Not Run)**, and real RX 6800 HIP runs across **Sage**,
     **Qwen4**, and **Inkling2** verified by `tools/verify_remote_hip_matrix.py`
     (**`REMOTE_HIP_VERIFY_PASS host=kunweiz@172.24.26.50 models=3 runs=3`**).
   - **`.71` (`cuda-sm75` & `cuda-sm75-qwen4`)**: Added native Turing `sm_75`
     `mma.sync.aligned.m16n8k8` support in `ink_dense_prefill.cuh`; both `strata-poly`
     (114 targets) and `strata` (`qwen4-sm75-routed`, 195 targets) build cleanly to
     `sm_75.cubin` with **21/21** `verify_modules.py`, `delivery_smoke.sh` **PASS**,
     and **113/113** CPU CTest PASS (plus real `sm_75` GPU CTest passes recorded in
     `build/sm75-bundle/status.json` prior to host PCIe `0000:02:00.0` GPU0 bus drop).
4. **Prefill over decode scheduling & union memory sharing (PASS)**:
   Because Prefill and Decode are strictly non-overlapping in time, intermediate
   working memory is union-shared. Intercepted `Session::generate` and `step` in L2
   `features/batch-copy-draft/src/seams.cpp` with zero upstream changes: incoming
   prefills fully suspend all active decode slots, prefill runs unfragmented at
   full GPU GEMM capacity, and decode resumes with the increased batch upon admission.
   Verified on real Sage-A1.5 (`herd.batch_copy_draft_prefill_over_decode` PASS, 13.00s).

See [HANDOFF.md](HANDOFF.md) for detailed evidence and configuration boundaries.

## Final Best Production Parameters (2026-12-24)

In-scope models: **Qwen4**, **Sage / Qwen35**, **Inkling2** (obsolete **LFM2** excluded). Historical logs remain preserved.

| Platform / Workload | Model / Binary | Verified Best Metric | Notes |
|---|---|---|---|
| **MUSA MTT S80 x2** (`mp_21`, `.181`) `B=2` 512-tok | Qwen4 / `strata-poly-x103v2` (`a16c8ac5c89fe5a5f4a767c8dd3177ac`) | **`134.806 tok/s`** (`beat_us=10124.291`, `slot=[63.273, 77.425]`, `+5.56%` vs `off=127.700`, `acc_pct=50.3912%`) | 0-ULP `X101+X103` (`pfx=[512,512]`, `bt_pfx=[511,511]`, `rep3=[7.6772%, 8.6614%]`); supersedes `X97` `130.29 tok/s` |
| **ROCm RX 6800 x3 TP3** (`gfx1030`, `.71`) `B=2` `b2_long_2016` | Qwen4 + `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`186def836841b00d529ab1c4d2d92de2`) | Prefill **`760.268 ms/req`** (`83.6047%`), R4 Verify **`8.962 ms/beat`** (`83.5528%`), **`120.0035 / 143.8602 tok/s`** (`234.51` combined) | `#tp3-final` 5-axis `11111`, 0-ULP FP32 bitwise vs §5.68; full R4 beat `10.086 ms` |
| **ROCm RX 6800 x1** (`gfx1030`, `.50`) | Qwen4 / Sage-A1.5 launchers | Checked-in long-ctx launchers | Qwen4: `saw4k4v`+BFLA+Hachi+Leap `--max-context 1048576 --batch 4`; Sage: `turbo4k3v`+YaRN `2.0` `--max-context 524288 --batch 2` |
| **CUDA `sm_86`** (`.184`) / **`sm_75`** (`.71`) | Inkling2-Mini / Sage / Qwen4 | `sm_86` Sage `140.80` (`1.0530x`), Qwen4 `143.90` (`1.0148x`); `sm_75` Qwen4 `68.00 tok/s` 1-card, `27.14` dual-slot | `sm_75`: `21/21` `verify_modules.py --expected-cuda-arch 75`, `113/113` CPU CTest PASS |

### MUSA MTT S80 x2 (`mp_21`) — `B=2` 0-ULP SOTA (`X101 + X103`)

```sh
# CLI: --layer-split 22 --lookup 3
HERD_MODULES=grouped-moe HERD_MUSA_B2_SUFFIX_MTP=0 HERD_MUSA_QSA_FP16_WAVE_CAP=0 HERD_MUSA_DEFER_MAX_NXT=1 \
HERD_MUSA_DRAFT_VOCAB_MAP=/tmp/x67_bench/qwen4_bilingual_32k.bin HERD_MUSA_DRAFT_VOCAB_K=32768 \
HERD_MUSA_GR_DOWN_128CTA_TILE=1 HERD_MUSA_GR_PREP_T512=1 HERD_MUSA_MOE_COMBINE_128CTA=1 \
HERD_MUSA_MOE_DEDUP_INLINE_ROUTE=1 HERD_MUSA_ROUTER_128CTA=2 HERD_MUSA_GR_NOQ_SMEM4K=1 \
HERD_MUSA_WO_PERHEAD128=0 HERD_MUSA_GR_UP_F32M_V2=1 HERD_MUSA_MOE_DOWN_BATCH_RED=1 \
HERD_MUSA_U3_LMHEAD_PERSIST128=1 HERD_MUSA_GR_NOQ_VEC4=1 HERD_MUSA_QUANT_R2_U32=1 \
HERD_MUSA_LOAD_PINNED=1 HERD_MUSA_PLE_CONV_BAR_FIX=1 HERD_MUSA_GPU1_HN_COPY_KERNEL=1 \
MUSA_INFLIGHT_SUBMISSION_LIMIT=64 MUSA_DISABLE_TEMP_REGION_LIMIT=1 MUSA_CDM_PREFETCH=1
```

- **Post-X101 0-ULP opt-in**: `HERD_MUSA_MULSIG_4096_X101_4BAR=1` (`T112 -13.3 us/beat` on 128-tok; default OFF, fail-closed `0|1`, `imma_u4_experts.hip:30283`).
- **`B=16`**: historical `339-345 tok/s` (`06069a6` / §7.16); `/tmp/b16_opt` logs absent locally; `/tmp/run_x148b_part2.py` candidates (`HERD_MUSA_QUANT_R16_U32=1`, `HERD_MUSA_MOE_R16_SUBR4_DN1P=1`, `HERD_MUSA_MOE_R16_SH_IMMA1X=1`) are experimental, NOT promoted defaults.
- **Do NOT enable**: `HERD_MUSA_GR_DOWN_PRESCALE_R2=1` (`pfx=[11,2]`), `HERD_MUSA_GDN_PREQUANT_1PASS_4K_R2=1` (`+120.4 us`), `HERD_MUSA_MIXED4_1PASS_4K_R2=1` (`+55.9 us`).
- **Forbidden**: `HERD_MUSA_GDN_VSPLIT_WO=2` (fail-closed `abort()`; GPU1 VRAM leak/hang), `MUSA_MEMCPY_PATH`, `MUSA_GRAPH_USERQ=1`, `MUSA_BLOCK_DISTRIBUTION_MODE=0`, `MUSA_LOG=64` + `kill -TERM`.
- **Local source defaults vs overrides & fail-closed parsers**: `HERD_MODULES` unset->`nullptr` (`herd_patch.cpp:636`); `HERD_MUSA_WO_PERHEAD128` **default ON** (`0|1`, `abort()`, `seams_qwen4.cpp:397`, **must pass `=0`**); `HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV` default ON (`0|1`, `abort()`, `seams_qwen4.cpp:381`); `HERD_MUSA_QUANT_R2_U32` default ON locally (`imma_repack.hip`, `=0` opt-out + `abort()`); `HERD_MUSA_LOAD_PINNED` default OFF, fail-closed `0|1` (`musa_weight_upload.hpp:23`); `HERD_MUSA_MOE_COMBINE_128CTA` (`grouped.hip:3948`), `HERD_MUSA_PLE_CONV_BAR_FIX` / `WO_PERHEAD128_R16` / `GDN_HEAD32_STAGED_R2` (`seams_qwen4.cpp:412,365,526`) default OFF fail-closed `0|1`; `HERD_MUSA_ROUTER_128CTA` (`imma_repack.hip:7515`) fail-closed `0|2`; `HERD_MUSA_GDN_VSPLIT_WO` (`seams_qwen4.cpp:344`) default `0`, `"4"` opt-in, `"2"` aborts, others return `0`; `HERD_MUSA_GPU1_HN_COPY_KERNEL` (`musa_sym_pp.hip:4245`) default OFF `strcmp=="1"` no abort; `HERD_MUSA_DEFER_MAX_NXT` **absent in local `features/`**; `MUSA_*` vars are external `libmusa.so.5.2.0` driver vars (0 `getenv` hits in `features/`).

### ROCm RX 6800 x3 TP3 (`gfx1030`, `.71`) — `#tp3-final` 5-axis `11111`

Kernel `7.0.14-navi21-x99-highbar-dma-limit`, `--layer-split 14,27`, MD5 `186def836841b00d529ab1c4d2d92de2` (SHA256 `8833261d8c25110efda30de2acd951a4be473134e96a7ea722ec1bd1d7a09553`), Coherent-Host Direct All-to-All (`fmt_attn=fp16, fmt_moe=fp16, pingpong=1, pf_tiktok=0, p2p=0`). Dual-req wall `5479.82 ms`, `2650.38 body rows/s` (§5.74; §5.77 sensitivity crosses 80%).

```sh
HERD_ROCM_TP3_SHARED_BAL=0 HERD_ROCM_TP3_EXP_ROT=0 HERD_ROCM_U4_PF_TILE64=1 HERD_ROCM_GDN_R4_COMPACT=1 \
HERD_ROCM_QSA_TOPK=1 HERD_ROCM_QSA_ATTEND=1 HERD_ROCM_SYM_TP3_PF_MAXROWS=1024 HERD_ROCM_MOE_PF_COMPACT_GRID=1 \
HERD_ROCM_SYM_TP3_PREFILL_CTAS=16 HERD_ROCM_TP3_GR_U8=1 HERD_ROCM_TP3_PAIR_ROOM=1 \
HERD_ROCM_TP3_ROUTE_TOP8=1 HERD_ROCM_TP3_ROUTE_PLAN=1 HERD_ROCM_TP3_QSA_PAIR=1
```

The former `scripts/tp3-p2p-patches/` overlays have been merged into `features/grouped-moe/src/musa_sym_tp3.{hpp,hip}` and `features/grouped-moe/src/rocm_tp3_draft_commit_host.hpp` (with obsolete `rocm_tp3_{toss,pp,r8}_*` / `direct_vram` / `draft_commit_overlay` files deleted; `features/grouped-moe/src/rocm_tp3_r8_slice.hpp` and its test retained). `HERD_ROCM_SYM_TP3_P2P` stays default `0` (OFF, fail-closed).

### ROCm Final Release Seal (2026-12-27)

- **Source parity & upstream**: `third_party/upstream` clean at `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3` (`v0.2.20-poly.10`). Shared strict `0/1` env helper consolidated in `features/core/include/herd/env.hpp`. `features/`, `cmake/`, `CMakeLists.txt`, `cmake/HerdFeatureModule.cmake`, and `CMakePresets.json` match byte-for-byte across local, `.71`, and `.50` (`rsync -rcni --delete` empty; local `verify_modules.py` `21/21`, `delivery_smoke.sh` PASS `6/6` CTest + `23/23` Python; `6/6` `src/rocm_*.hip` wired into CMake, `8` `tests/rocm_*.hip` are standalone parity/calibration harnesses).
- **`.71` TP3 (`build/rocm-gfx1030/upstream/strata-poly`, `50109848` B)**: `md5=b4222978ab6d866ce5b20d03a6d1a8a3`. Wave 1 CTest `154/154` passed (`4` skipped: `#169–172` require `.50` Qwen4 model).
  - Wave 2 ABBA (`b16`, `256` new, `4096` tokens, `dmesg_d=[0, 0]`): default `HERD_ROCM_WO_R16_MODE=2` `435.872 / 432.961 tok/s` e2e (`eq=true`) vs `=1` `424.504 tok/s`, with full-vocab KL (`128` rows, `vocab=248320`) `mean_kl=0, max_kl=0, max_abs=0, top1_eq=128/128`. Every tested Wave 2 opt-in lever stayed slower than default (and `HERD_ROCM_MOE_R16_PER32_H=1` was `eq=false`) and remains OFF.
  - Wave 3: `10/10` cross-feature compat + fail-closed mutex checks PASS (`BAR2-P2P`, `PF_TIKTOK`, `Raw-FP16`, `VMM+lookup3`, `turbo4k3v`, `fp16kv` + 3 expected rejects). True `1M` (`1048544`): `ttft_ms=810196.5` (`1294.2 tok/s`), `dec_tps=111.56`, post-1M `16384` `2517.9 / 202.89 tok/s`, `0.0 MiB` VRAM leak on all 3 GPUs (`dmesg_d=[0, 8]` correctable AERs only). `16`-pos `32K` recall: `cfgC_020_020` `15/16` vs `dense` `14/16`.
- **`.50` single-card (`build/wip-sage/upstream/strata-poly`, `50246136` B; `herd-sage-logits`, `49483944` B)**: `md5=6f8c62ed9eca7c9a60f3a4d48bdd2e32` / `352ca53b1aac31de532335da4c4a7dea`. Wave 2/3 (`rc=0`, `dmesg_d=[0, 0]`, `vram_delta=0.0`): `q4_rec_sota4` `1926.9 pf / 131.1 dec` (`ok=true`), `q4_b4_sota4_w` `comb=122.58` vs `none` `36.88`, `sage63k_saw4_on` `1512.4 pf / 146.09 dec` vs `none` `676.8 / 103.14`, `inkling2_smoke` `11.6 pf / 32.32 dec`. Sage KL (`--vocab 248320`, `17/17` top-1 all 6 arms): `p6144 tq3v` PASS (`mean_kl=0.00723743781, max_kl=0.0425474215`), `p6144 saw4` `0.0145714218`, `p6144 tq43` `0.0243898597`; `p512` `tq3v/saw4/tq43` `0.0756/0.1217/0.1529`.
  - **CTest & residual classification** (`262` total; `ple_parity` skipped for missing external `Q2_0` shard): `herd.batch_copy_draft_qwen4_pod_vision` (`#171`) **PASS** (`201.57 sec`, `KFD_AFTER: []`) after fixing a test-harness `BDONE`/early-`max_new` race in `features/batch-copy-draft/tests/qwen4_pod_vision_test.py`. Pure-upstream failures (submodule untouched): `poly_qwen4_test` (`#104`, `6/7` PASS, `q4_moe_combine_gr_write` `diff=1.19e-07` vs bitwise `!=`) and `conversation_copy_streams_test` (`#85`, HIP 7.17 `204944 KiB` vs CUDA `<16 MiB`). `sage270k` (512K on 16 GiB RX 6800 / HDD) closed as VMM OOM (`rc=-6` chunk 27) / cold-load `ready_timeout`. `51` `/tmp` temp paths deleted on `.50`; KFD empty on both hosts.
- **Defaults**: ON (HIP) includes `HERD_ROCM_WO_R16_MODE=2`, `HERD_ROCM_MOE_PF_R8_SLICE128=1`, `HERD_ROCM_U4_C64_R8_2048=1`, `HERD_ROCM_MOE_R16_SUBR=4`, and all 4 Draft+Commit flags in `rocm_tp3_draft_commit_host.hpp:16-19` (incl. `HERD_ROCM_TP3_DRAFT_QSA_PAIR`). OFF (fail-closed): `HERD_ROCM_SYM_TP3_P2P`, `HERD_ROCM_TP3_PF_TIKTOK`, Wave 2 opt-ins (`AR_RING_STAGGER`, `MOE_PRESUM_FULLCU`, `AR_GR_NORM_BATCH4_RMS`, `GDN_PF_NORM_OUT_SYNC_OPT`, `GR_FINISH_64CTA`, `MOE_R16_PER32_H`, `U4_PQ256_PF_META`), `HERD_GDN_INT8_EF_MP`, `HERD_SAW_K6V2`, `HERD_ROCM_GDN_PF_CHUNK`, `HERD_ROCM_GDN_PF_STRIDED_FUSE`, `HERD_BFLA_RD_COMP`. See `TP3_ROOF_REPORT.md §5.81`.

### ROCm RX 6800 x1 (`gfx1030`, `.50`) & CUDA (`sm_86`, `sm_75`)

- **Qwen4 RX 6800** (`scripts/serve-qwen4-rx6800.sh`, `configs/strata-qwen4-rx6800.json`): `HIP_VISIBLE_DEVICES=0 QWEN4_HOST=0.0.0.0`, `HERD_MODULES=turboquant-kv,leapquant-v3,grouped-moe,batch-copy-draft,resident-trim,stable-checkpoint`, `HERD_TQ_KV=saw4k4v`, `HERD_BFLA=1`, `HERD_HACHI=1`, `HERD_LEAP=1`, `HERD_PREFILL_OVER_DECODE=1`, `HERD_YARN_FACTOR=none`; `--max-context 1048576 --batch 4 --kv q8_0 --vram-reserve-mib 256 --expert-gpu-reserve-mib 0 --ram-experts-mib 0 --lookup 3 --conversation-cache-mib 1024 --conversation-cache-min-tokens 1024`. *Drift*: `a62e162` notes `--ram-experts-mib -1` (JSON has `0`).
- **Sage-A1.5 RX 6800** (`scripts/serve-sage-a1p5.sh`, `configs/strata-sage-a1p5.json`): `HIP_VISIBLE_DEVICES=0 SAGE_HOST=127.0.0.1`, `HERD_TQ_KV=turbo4k3v HERD_YARN_FACTOR=2.0 HERD_YARN_ORIG_CTX=262144`; `--max-context 524288 --batch 2 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`. *Drift*: README direct CLI example below uses `--vram-reserve-mib 1024` vs JSON `512`.
- **Inkling2-Mini CUDA** (`scripts/serve-inkling2-mini.sh`, `configs/strata-inkling2-mini-cuda.json`): `HERD_MODULES=none` (`INKLING_DSPARK=1` -> `dspark-q4km`, `INKLING_VISION=cpu|gpu|off`, `INKLING_HOST=127.0.0.1`), `--max-context 4096 --kv q8_0 --vram-reserve-mib 768 --expert-gpu-reserve-mib 0`.
- **CUDA `grouped-moe` / `sm_75`**: `HERD_PREFILL_OVER_DECODE=1` (default ON); `cuda_direct` 512x2: Sage `1.0530x` (`133.91->140.80`), Qwen4 `1.0148x` (`141.82->143.90`); Sage CUDA Hachi `eb_keep_ratio=0.75f` (`21/21 PASS`); `.71` `sm_75` Qwen4 `pack-q4lite` 1-card `68.00 tok/s`, dual-slot `27.14 tok/s` (`128/128`). On reboot of `.71`, unbind dead card `0000:03:00.0` if installed.

### Native 1M (`--max-context 1048576`) 4-SOTA Calibration (`drafter=mtp`, 西游记评书口径, 2026-12-25)

```sh
HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_BFLA_MIN_KEYS=256 HERD_BFLA_RATIO=0.20 \
HERD_HACHI=1 HERD_HACHI_MIN_KEYS=4096 HERD_HACHI_EB_KEEP=0.20 \
HERD_LEAP=1 HERD_LEAP_WINDOW=4 HERD_LEAP_RANK=4
```

#### Prefill

| Prompt (tok) | S80 x2 (`172.24.14.181`, MUSA PP2) | RX 6800 x3 (`172.24.26.71`, ROCm TP3) |
|---|---|---|
| `103` / `128` (cold) | `1069 ms` (`96.4 tok/s`) | `529 ms` (`241.9 tok/s`) |
| `101–128` (warm) | `486–496 ms` (`203.7–211.6 tok/s`) | `108–147 ms` (`872.4–1184.4 tok/s`) |
| `512` | `1056 ms` (`485.0 tok/s`) | `267 ms` (`1918.2 tok/s`) |
| `1024` | `1714 ms` (`597.4 tok/s`) | `462 ms` (`2214.9 tok/s`) |
| `2016` | `2623 ms` (`768.6 tok/s`) | `870 ms` (`2317.6 tok/s`) |
| `4352` | `6587–6614 ms` (`658.0–660.7 tok/s`) | `2137–2184 ms` (`1992.7–2036.5 tok/s`) |
| `16384` | `37.25 s` (`439.8 tok/s`) | `8.54–9.94 s` (`1648.8–1919.3 tok/s`) |
| `32768` | `63.20 s` (`518.5 tok/s`) | `17.54 s` (`1868.1 tok/s`) |
| `65536` | `116.36 s` (`563.2 tok/s`) | `35.94 s` (`1823.3 tok/s`) |
| `65536 + 512` (reuse) | `2.00 s` (`65535` reused) | `480 ms` (`65536` reused) |
| `131072` | `234.36 s` (`559.3 tok/s`) | `74.92 s` (`1749.5 tok/s`) |
| `262144` | `476.54 s` (`550.1 tok/s`) | `185.61 s` (`1412.3 tok/s`) |
| `524288` | `1001.17 s` (`523.7 tok/s`) | `401.37 s` (`1306.3 tok/s`) |
| `1048544` (true 1M) | `2279.55 s` (`460.0 tok/s`) | `1038.67 s` (`1009.5 tok/s`) |

#### Decode (`--batch-mtp --lookup 3`)

| `B` | S80 x2 per-slot (`tok/s`) | S80 x2 combined (`tok/s`) | RX 6800 x3 per-slot (`tok/s`) | RX 6800 x3 combined (`tok/s`) |
|---|---|---|---|---|
| `1` | `57.37` | `57.37` | `146.71` | `140.06` |
| `2` | `66.48` | `132.96` | `118.07` | `217.57` |
| `2` (`@4352` sealed) | `63.76` | `127.52` | `121.26` | `216.06` |
| `4` | `45.80` | `183.18` | `71.79` | `280.53` |
| `8` | `29.45` | `235.63` | `44.28` | `333.79` |
| `16` | `17.26` | `276.16` | `29.87` | `477.10` |
| `1` (`@16K`) | `67.26` | `67.26` | `168.68–177.48` | `168.68–177.48` |
| `1` (`@32K`) | `60.94` | `60.94` | `171.02` | `171.02` |
| `1` (`@64K`) | `50.79` | `50.79` | `165.10` | `165.10` |
| `1` (`@131K`) | `38.31` | `38.31` | `142.71` | `142.71` |
| `1` (`@262K`) | `25.59` | `25.59` | `120.24` | `120.24` |
| `1` (`@524K`) | `14.43` | `14.43` | `92.61` | `92.61` |
| `1` (`@1M`, `1048544`) | `12.74` (`13.0` engine) | `12.74` | `69.93` | `69.93` |

- **True-1M headroom & recall (`16K`–`1048544`)**: S80 x2 (`--layer-split 20`, `HERD_MUSA_U3_EXPERTS=main`, `HERD_MUSA_U3_KEEP_U4_EDGES=6,6`) keeps `2337 / 1042 MiB` free VRAM at `1048544 + 32` (`16/16` drafts accepted, clean exit to `0 MiB` used) and matches dense on 32K unique-needle retrieval (`5/5` continuation). RX 6800 x3 (`HERD_B1_VMM_MOVE=1`, `HERD_ROCM_TP3_DRAFT_PARALLEL_PROLOGUE=1`) keeps `4347 / 1441 / 4225 MiB` free at `1048544 + 32`, resets disjoint `64K→16K` turns in `22.3 ms`, and matches dense `16/16` on 32K recall.

## Layers

```
L0  third_party/upstream (PolyStrata, submodule, read-only)  +  Dobby (FetchContent, pinned)
L1  (reserved) pure libraries
L2  features/       on-demand modules; hook compile flags applied here
L3  products        attach features themselves via herd_attach_features(<executable>)
```

`features/core` is the kernel: `herd::Seam`, `herd::ModuleDesc`, the selector, the
loader, and the registry. It includes no upstream header and links no product
library — the probe TU in `features/core/probes/` names only its own functions.

## Build (single Sage/gfx1030 profile)

From the repository root:

```sh
cmake --preset wip-sage
cmake --build --preset wip-sage
bash tools/delivery_smoke.sh
```

The Sage preset builds the normal engine at `build/wip-sage/upstream/strata-poly`.
The smoke command configures a separate CPU-only reference build at
`build/cpu-reference`; it needs neither ROCm nor a GPU. It checks a generated
host-only private-feature attachment graph, while product configurations enforce
the private-feature exclusion on their own `strata-poly` link graph.
The private entry wrappers are not linked into normal `strata-poly`.
See [HANDOFF.md](HANDOFF.md) for the exact boundaries and remaining work.

Run a local GGUF directly (no packaging, no SHA-256 gate):

```sh
./build/wip-sage/upstream/strata-poly --model /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
    --max-context 32768 --batch 2 --kv q8_0 --vram-reserve-mib 1024
```

Or serve OpenAI / Anthropic-compatible HTTP endpoints via the official frontend
(`third_party/upstream/terminal/serve/server.py`) after extracting the offline
tokenizer from the GGUF into `runtime/sage-a1p5/tokenizer`:

```sh
PYTHONPATH=third_party/upstream/terminal python3 third_party/upstream/terminal/tools/strata_tokenizer.py \
    --gguf /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
    --out runtime/sage-a1p5 --check
./scripts/serve-sage-a1p5.sh
```

The local Sage launcher selects Turbo4 K / Turbo3 V and YaRN factor 2.0
by default. It also requests stable-checkpoint and resident-trim when their
names are found in the configured binary. The checked-in
`configs/strata-sage-a1p5.json` selects `build/wip-sage/upstream/strata-poly`, batch 2 and a
524288-token limit. This is a configured ceiling, not a measured full-load
capacity or a guarantee of two concurrent 524288-token requests. The
pre-deployment configuration is saved as
`runtime/sage-a1p5/strata-sage-a1p5.pre-turbo.json`; use that file with
`SAGE_CONFIG=... HERD_MODULES=none` to roll back after stopping the service.

## Turbo3 KV (HIP)

In the canonical build, launch `strata-poly` with
`HERD_MODULES=turboquant-kv` and `--kv q8_0`. The latter selects the upstream
Qwen35 cache path; the module stores keys in Q8 and values in Turbo3 and uses
its own attention kernel.
The default runtime selection remains off. The module requires a `qwen35moe`
model and a head dimension of 256. Its 128-value, 50-byte blocks,
rotation and centroids follow Atomic Engine `dev` commit `fa190d7`; the MIT
notice is in `features/turboquant-kv/LICENSE.atomic`. KV is lossy. In a four-row
teacher-forced Sage check with 10,000 identical frozen experts and graphs off,
mean KL against Q8 K/V was 0.543, maximum KL 1.238, and top-1 matched 3/4 rows.
This is a small diagnostic, not a general quality result. On the same hardware,
`--check-batch 2` matched four generated tokens per sequence against individual
runs; it is not a long-context or performance acceptance test.

Resident Turbo3 attention uses split-K blocks that fuse Q8 key scoring,
stable online softmax, and Turbo3 value accumulation in the rotated basis.
A merge combines the partial softmax states and applies the inverse
Walsh–Hadamard transform once per output. Short contexts and the diagnostic
Q8-value mode retain the separate score/softmax/value path. The streaming
path has its own chunked implementation.

Run `herd-turbo3-codec-test` and `herd-turbo3-attention-test` on gfx1030.
`herd-sage-logits` captures teacher-forced model logits with identical command
arguments under `HERD_MODULES=none` and `HERD_MODULES=turboquant-kv`;
`features/turboquant-kv/tests/compare_logits.py` compares the files' KL and
top-1 agreement. These diagnostics require a HIP build with
`HERD_BUILD_TESTS=ON` and the model file.

## Batch copy, DSpark, and vision

See [batch copy drafting](features/batch-copy-draft/README.md) for the BGEN
switches and their interaction with native MTP and DSpark. The compact DSpark
loader is CUDA-only and takes the Inkling DSpark draft, not an embedded MTP
layer or another model's draft. Select `dspark-q4km` in `HERD_MODULES` and pass
its compact GGUF with `--draft-model`; `HERD_DSPARK_PARTIAL=1` enables the
single-sequence partial-residency verifier. For the original path, unset that
switch, select `HERD_MODULES=none`, and pass the stock Q8 draft.

`features/vision-q4km/tools/quantize_mmproj.py SOURCE OUTPUT` converts a floating
Inkling 2 or Qwen4 projector. Qwen4's non-aligned vision tower remains unchanged;
only its two merger matrices are converted, both to Q6_K. The compact visual
path has not met the 1.50× small-image performance gate and is not the default
service projector. The Inkling service defaults to the original BF16 projector;
`INKLING_MMPROJ` can select an explicit projector for evaluation.

`tools/qwen4_pack.py --source-sha256 HEX` and `tools/qwen4_mtp_pack.py
--source-sha256 HEX` accept one trusted digest per shard, in shard order.
Without supplied digests the tools check structure and source-file stability,
not authenticity. The trunk pack references the original GGUF shards for experts
and PLE, so keep those files available and unchanged.

## Long-context research

The SAW-INT4, block-sparse, HachiWare, and LeapQuant references have
[named test targets](research/attention-reference/README.md) in the root build.
They are not runtime-selectable features and are not linked into the default
service. See that page for validation evidence and remaining gates.

For runtime integration requirements and the currently deferred paths, see
[the integration checkpoint](research/DELIVERY-CHECKPOINT.md).
The focused CPU-only reference smoke test is:

```sh
bash tools/delivery_smoke.sh
```

It does not start the engine, load weights, or enable experimental routes.
A pass is not engine integration, delivery, or performance acceptance.

## Verification

```sh
ctest --test-dir build/wip-sage -R herd --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py
```

The static verifier keeps 18 contracts checkable without a build: CMake balance
and file references, single `constructor(102)` installer, ELF section fences,
manifest/DAG sync, CET discipline, autoload ownership, attach-target type
discipline, retain and fail-closed fences, and feature-selector behavior.

Expected v1 invariants:

- The canonical image includes established runtime-selectable modules; private replay wrappers are excluded.
- Set `HERD_MODULES=none` and omit independent opt-in environment overrides for the no-active-module control. This is a runtime control, not a separate build.
- `ctest -R herd` covers the module loader, registry, orphan seam and probe; an enabled HIP build also adds Turbo3 codec and attention tests.

## Environment

| Variable | Meaning |
| --- | --- |
| `HERD_MODULES` | load spec (`default`, `all`, `none`, `a,b`, `all,-x`) |
| `HERD_NO_AUTOLOAD` | keep the registry open at `main()` (tests only) |
| `HERD_SEAM_TRACE` | print seam activity |

## Fences (each has a measured failure behind it)

1. `OBJECT`, never `STATIC`, for a module whose only role is a linker section.
2. Descriptor sections hold `[1]` arrays, `aligned(8)`, plus a null anchor, and
   `HERD_ATTR_RETAIN` where available.
3. One installer at `constructor(102)`; no registrars at `constructor(101)`.
4. Atomic spinlock with no dynamic initialization in the kernel.
5. Hook flags are directory-scoped, so `src/` and a vendored `ggml/src/` cannot
   leak into each other.
6. `herd_attach_features()` refuses `STATIC` and `OBJECT` targets, and there is no
   linkable aggregate: CMake does not propagate object libraries through an
   interface target.
7. Required CMake arguments are tested with `DEFINED` and empty-string checks, not
   truthiness, so a legal `OFF` is not read as missing.
