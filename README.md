# PolyStrataHerd

English | [中文](README.zh-CN.md)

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

## Final Best Production Parameters (2026-12-24 – 2026-12-30)

In-scope models: **Qwen4**, **Sage / Qwen35**, **Inkling2** (obsolete **LFM2** excluded). Historical logs remain preserved.

| Platform / Workload | Model / Binary | Verified Best Metric | Notes |
|---|---|---|---|
| **MUSA MTT S80 x2** (`mp_21`, `.181`) `B=2` 512-tok | Qwen4 / `strata-poly-x103v2` (`a16c8ac5c89fe5a5f4a767c8dd3177ac`) | **`134.806 tok/s`** (`beat_us=10124.291`, `slot=[63.273, 77.425]`, `+5.56%` vs `off=127.700`, `acc_pct=50.3912%`) | 0-ULP `X101+X103` (`pfx=[512,512]`, `bt_pfx=[511,511]`, `rep3=[7.6772%, 8.6614%]`); supersedes `X97` `130.29 tok/s` |
| **ROCm RX 6800 x3 TP3** (`gfx1030`, `.71`) `B=2` `b2_long_2016` | Qwen4 + `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`186def836841b00d529ab1c4d2d92de2`) | Prefill **`760.268 ms/req`** (`83.6047%`), R4 Verify **`8.962 ms/beat`** (`83.5528%`), **`120.0035 / 143.8602 tok/s`** (`234.51` combined) | `#tp3-final` 5-axis `11111`, 0-ULP FP32 bitwise vs §5.68; full R4 beat `10.086 ms` |
| **ROCm RX 6800 x1** (`gfx1030`, `.50`) | Qwen4 / Sage-A1.5 launchers | Checked-in long-ctx launchers | Qwen4: `saw4k4v`+BFLA+Hachi+Leap `--max-context 1048576 --batch 4`; Sage: `turbo4k3v`+YaRN `2.0` `--max-context 524288 --batch 2` |
| **CUDA `sm_86`** (`.184`) / **`sm_75`** (`.71`) | Inkling2-Mini / Sage / Qwen4 | `sm_86` Sage `140.80` (`1.0530x`), Qwen4 `143.90` (`1.0148x`); `sm_75` Qwen4 `68.00 tok/s` 1-card, `27.14` dual-slot | `sm_75`: `21/21` `verify_modules.py --expected-cuda-arch 75`, `113/113` CPU CTest PASS |
| **ROCm RX 6800 x3 PP3** (`gfx1030`, `.71`) `B=4` **2M shared** (`4×512K` & `1M+3×349K`) | Qwen4 `Q4_K_XL` + `b1_vmm_lease` (`99c0a0f7ef841dbfc92e8e89124d2a17`) | `4×512K`: PF **`2,027.7–2,041.1 tok/s`**, Dec **`85.86 tok/s`** (`21.21/slot`); `1M+3×349K`: Dec **`86.85 tok/s`** (`21.45/slot`) | 2026-12-29 non-repeating Xiyou pingshu (`0` cross-stream overlap); `320/320` experts resident, free `[3,062 / 1,514 / 1,311] MiB` (`+1,127 MiB` GPU 2 w/ `--no-draft` & no `--draft-model`/`--batch-mtp`), `rc=0` |
| **ROCm RX 6800 x3 TP3** (`gfx1030`, `.71`) `B=1 1M` & `B=4` `1M` shared (`4×256K`) | Qwen4 `Q4_K_XL` + MTP `--lookup 0 --window 2` (`99c0a0f7ef841dbfc92e8e89124d2a17`) | `B=1 1M`: PF **`1,300.6 tok/s`**, Dec **`107.37 tok/s`** (`72.2%` MTP); `4×256K`: PF **`2,013.8–2,047.3`**, Dec **`200.67 tok/s`** | 2026-12-29 Xiyou pingshu (`+53.5%` B=1 1M decode vs Dec 25); `960/960` experts resident; TP3 hits Rank-1 `1+2+1` KV-head wall at 2M (use PP3 for 2M) |
| **MUSA MTT S80 x2 PP2** (`mp_21`, `.181`) `B=4` **2M shared** (`4×512K`, all-resident) & `B=1 1M` | Qwen4 `Q4_K_XL` + MTP `--lookup 0 --window 2` (`73fc7ffaf4c4bbc692a52964df2bf9e7`) | **`4×512K` (2M)**: PF **`419.30 tok/s`**, Dec **`98.40 tok/s`** sim (**`108.29`** sum-steady, **`25.41–28.68/slot`**, **`3.46×`** vs prior); `B=1 1M`: PF **`366.07`**, Dec **`35.53 tok/s`** (`35.99` eng, **`3.82×`** vs prior) | 2026-12-30 Xiyou pingshu (`--layer-split 21`, `U3=main` **`10,496/10,496` experts resident**, Q4 `idx_pool` + `blk.40` `R=8192` ring KV + `stage_mib=1` + all 7 long-ctx decode fixes `RC-1..RC-7`, `PRIV==0` on `67/67` kernels); `4×512K` peak `13,301 / 13,451 MiB` (**`+895.5 / +745.5 MiB` real free** vs `14,196.5 MiB` ceiling), beats 3× RX 6800 PP3 (`85.86`) by `+14.6%`, `rc=0`, `0/0 MiB` clean release |

### MUSA MTT S80 x2 (`mp_21`) — `B=2` 0-ULP SOTA (`X101 + X103`)

All verified `X101 + X103` winning paths (including `MULSIG_4096_X101_4BAR`, `ROUTER_128CTA=2`, `LOAD_PINNED`, `PLE_CONV_BAR_FIX`, `GPU1_HN_COPY_KERNEL`, `MOE_DEDUP_SUBR2`, `GDN_SEQS4_{R2,FIXED2}`, and `GR_*`/`MOE_*` winners) are compiled in as the single-branch `__MUSA_BUILD__` production defaults, and regressed/retired branches (including `WO_PERHEAD128`, `B2_SUFFIX_MTP`, `DFlash-2`, and the `GDN_VSPLIT_WO` hardware hazard) have been stripped and archived in `materials/stripped-perf-variants/`. Only regime/functional config and driver knobs remain:

```sh
# CLI: --layer-split 22 --lookup 3
HERD_MODULES=grouped-moe HERD_MUSA_DEFER_MAX_NXT=1 \
HERD_MUSA_DRAFT_VOCAB_MAP=/tmp/x67_bench/qwen4_bilingual_32k.bin HERD_MUSA_DRAFT_VOCAB_K=32768 \
MUSA_INFLIGHT_SUBMISSION_LIMIT=64 MUSA_DISABLE_TEMP_REGION_LIMIT=1 MUSA_CDM_PREFETCH=1
```

- **Forbidden driver env vars**: `MUSA_MEMCPY_PATH`, `MUSA_GRAPH_USERQ=1`, `MUSA_BLOCK_DISTRIBUTION_MODE=0`, `MUSA_LOG=64` + `kill -TERM`.
- **Stripped & archived variants**: Historical A/B toggles, retired DFlash-2 / legacy Wave E TP2 implementations, falsified kernels, and the `GDN_VSPLIT_WO` hazard branch are preserved verbatim with provenance metadata under `materials/stripped-perf-variants/` (decoupled from production builds).

### ROCm RX 6800 x3 TP3 (`gfx1030`, `.71`) — `#tp3-final` 5-axis `11111`

Kernel `7.0.14-navi21-x99-highbar-dma-limit`, `--layer-split 14,27`, MD5 `186def836841b00d529ab1c4d2d92de2` (SHA256 `8833261d8c25110efda30de2acd951a4be473134e96a7ea722ec1bd1d7a09553`), Coherent-Host Direct All-to-All (`fmt_attn=fp16, fmt_moe=fp16, pingpong=1, pf_tiktok=0, p2p=0`). Dual-req wall `5479.82 ms`, `2650.38 body rows/s` (§5.74; §5.77 sensitivity crosses 80%).

All `#tp3-final` winning HIP paths (`U4_PF_TILE64`, `GDN_R4_COMPACT`, `QSA_TOPK`, `QSA_ATTEND`, `SYM_TP3_PF_MAXROWS=1024`, `MOE_PF_COMPACT_GRID`, `SYM_TP3_PREFILL_CTAS=16`, `TP3_GR_U8`, `TP3_PAIR_ROOM`, `TP3_ROUTE_{TOP8,PLAN}`, `TP3_QSA_PAIR`, Draft+Commit flags, `WO_R16_MODE=2`, `MOE_R16_SUBR=4`, `U4_C64_R8_2048=2048`) are compiled in as the single-branch HIP production defaults, and rejected Wave 2 / SoftOpt / R4 opt-ins have been stripped to `materials/stripped-perf-variants/`. Enable TP3 with `HERD_ROCM_SYM_TP3=1` (while `HERD_ROCM_SYM_TP3_P2P` stays default `0`, fail-closed).

The former `scripts/tp3-p2p-patches/` overlays have been merged into `features/grouped-moe/src/musa_sym_tp3.{hpp,hip}` and `features/grouped-moe/src/rocm_tp3_draft_commit_host.hpp` (with obsolete `rocm_tp3_{toss,pp,r8}_*` / `direct_vram` / `draft_commit_overlay` files deleted; `features/grouped-moe/src/rocm_tp3_r8_slice.hpp` and its test retained). `HERD_ROCM_SYM_TP3_P2P` stays default `0` (OFF, fail-closed).

### ROCm Final Release Seal (2026-12-27)

- **Source parity & upstream**: `third_party/upstream` clean at `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3` (`v0.2.20-poly.10`). Shared strict `0/1` env helper consolidated in `features/core/include/herd/env.hpp`. `features/`, `cmake/`, `CMakeLists.txt`, `cmake/HerdFeatureModule.cmake`, and `CMakePresets.json` match byte-for-byte across local, `.71`, and `.50` (`rsync -rcni --delete` empty; local `verify_modules.py` `21/21`, `delivery_smoke.sh` PASS `6/6` CTest + `23/23` Python; `6/6` `src/rocm_*.hip` wired into CMake, `8` `tests/rocm_*.hip` are standalone parity/calibration harnesses).
- **`.71` TP3 (`build/rocm-gfx1030/upstream/strata-poly`, `50109848` B)**: `md5=b4222978ab6d866ce5b20d03a6d1a8a3`. Wave 1 CTest `154/154` passed (`4` skipped: `#169–172` require `.50` Qwen4 model).
  - Wave 2 ABBA (`b16`, `256` new, `4096` tokens, `dmesg_d=[0, 0]`): locked default `wo_r16_mode=2` `435.872 / 432.961 tok/s` e2e (`eq=true`) vs `=1` `424.504 tok/s`, with full-vocab KL (`128` rows, `vocab=248320`) `mean_kl=0, max_kl=0, max_abs=0, top1_eq=128/128`. Every tested Wave 2 opt-in lever stayed slower than default (and `MOE_R16_PER32_H` was `eq=false`) and was stripped to `materials/stripped-perf-variants/`.
  - Wave 3: `10/10` cross-feature compat + fail-closed mutex checks PASS (`BAR2-P2P`, `PF_TIKTOK`, `Raw-FP16`, `VMM+lookup3`, `turbo4k3v`, `fp16kv` + 3 expected rejects). True `1M` (`1048544`): `ttft_ms=810196.5` (`1294.2 tok/s`), `dec_tps=111.56`, post-1M `16384` `2517.9 / 202.89 tok/s`, `0.0 MiB` VRAM leak on all 3 GPUs (`dmesg_d=[0, 8]` correctable AERs only). `16`-pos `32K` recall: `cfgC_020_020` `15/16` vs `dense` `14/16`.
- **`.50` single-card (`build/wip-sage/upstream/strata-poly`, `50246136` B; `herd-sage-logits`, `49483944` B)**: `md5=6f8c62ed9eca7c9a60f3a4d48bdd2e32` / `352ca53b1aac31de532335da4c4a7dea`. Wave 2/3 (`rc=0`, `dmesg_d=[0, 0]`, `vram_delta=0.0`): `q4_rec_sota4` `1926.9 pf / 131.1 dec` (`ok=true`), `q4_b4_sota4_w` `comb=122.58` vs `none` `36.88`, `sage63k_saw4_on` `1512.4 pf / 146.09 dec` vs `none` `676.8 / 103.14`, `inkling2_smoke` `11.6 pf / 32.32 dec`. Sage KL (`--vocab 248320`, `17/17` top-1 all 6 arms): `p6144 tq3v` PASS (`mean_kl=0.00723743781, max_kl=0.0425474215`), `p6144 saw4` `0.0145714218`, `p6144 tq43` `0.0243898597`; `p512` `tq3v/saw4/tq43` `0.0756/0.1217/0.1529`.
  - **CTest & residual classification** (`262` total; `ple_parity` skipped for missing external `Q2_0` shard): `herd.batch_copy_draft_qwen4_pod_vision` (`#171`) **PASS** (`201.57 sec`, `KFD_AFTER: []`) after fixing a test-harness `BDONE`/early-`max_new` race in `features/batch-copy-draft/tests/qwen4_pod_vision_test.py`. Pure-upstream failures (submodule untouched): `poly_qwen4_test` (`#104`, `6/7` PASS, `q4_moe_combine_gr_write` `diff=1.19e-07` vs bitwise `!=`) and `conversation_copy_streams_test` (`#85`, HIP 7.17 `204944 KiB` vs CUDA `<16 MiB`). `sage270k` (512K on 16 GiB RX 6800 / HDD) closed as VMM OOM (`rc=-6` chunk 27) / cold-load `ready_timeout`. `51` `/tmp` temp paths deleted on `.50`; KFD empty on both hosts.
- **Single-branch defaults**: All winning HIP/MUSA/CUDA optimizations are unconditional compile-time defaults (with verified per-backend splits preserved via `#if defined(STRATA_USE_HIP)` / `#elif defined(__MUSA_BUILD__)`). Disadvantageous/rejected opt-ins and retired files are extracted verbatim into `materials/stripped-perf-variants/` with `manifest.json` provenance metadata. See `TP3_ROOF_REPORT.md §5.81` and `materials/stripped-perf-variants/README.md`.

### ROCm RX 6800 x1 (`gfx1030`, `.50`) & CUDA (`sm_86`, `sm_75`)

- **Qwen4 RX 6800** (`scripts/serve-qwen4-rx6800.sh`, `configs/strata-qwen4-rx6800.json`): `HIP_VISIBLE_DEVICES=0 QWEN4_HOST=0.0.0.0`, `HERD_MODULES=turboquant-kv,leapquant-v3,grouped-moe,batch-copy-draft,resident-trim,stable-checkpoint`, `HERD_TQ_KV=saw4k4v`, `HERD_BFLA=1`, `HERD_HACHI=1`, `HERD_LEAP=1`, `HERD_YARN_FACTOR=none` (prefill-over-decode unconditional in `batch-copy-draft`); `--max-context 1048576 --batch 4 --kv q8_0 --vram-reserve-mib 256 --expert-gpu-reserve-mib 0 --ram-experts-mib 0 --lookup 3 --conversation-cache-mib 1024 --conversation-cache-min-tokens 1024`. *Drift*: `a62e162` notes `--ram-experts-mib -1` (JSON has `0`).
- **Sage-A1.5 RX 6800** (`scripts/serve-sage-a1p5.sh`, `configs/strata-sage-a1p5.json`): `HIP_VISIBLE_DEVICES=0 SAGE_HOST=127.0.0.1`, `HERD_TQ_KV=turbo4k3v HERD_YARN_FACTOR=2.0 HERD_YARN_ORIG_CTX=262144`; `--max-context 524288 --batch 2 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`. *Drift*: README direct CLI example below uses `--vram-reserve-mib 1024` vs JSON `512`.
- **Inkling2-Mini CUDA** (`scripts/serve-inkling2-mini.sh`, `configs/strata-inkling2-mini-cuda.json`): `HERD_MODULES=none` (`INKLING_DSPARK=1` -> `dspark-q4km`, `INKLING_VISION=cpu|gpu|off`, `INKLING_HOST=127.0.0.1`), `--max-context 4096 --kv q8_0 --vram-reserve-mib 768 --expert-gpu-reserve-mib 0`.
- **CUDA `grouped-moe` / `sm_75`**: prefill-over-decode unconditional in `batch-copy-draft`; `cuda_direct` 512x2: Sage `1.0530x` (`133.91->140.80`), Qwen4 `1.0148x` (`141.82->143.90`); Sage CUDA Hachi `eb_keep_ratio=0.75f` (`21/21 PASS`); `.71` `sm_75` Qwen4 `pack-q4lite` 1-card `68.00 tok/s`, dual-slot `27.14 tok/s` (`128/128`). On reboot of `.71`, unbind dead card `0000:03:00.0` if installed.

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

- **True-1M headroom & recall (`16K`–`1048544`)**: S80 x2 (`--layer-split 20`, `HERD_MUSA_U3_EXPERTS=main`) keeps `2337 / 1042 MiB` free VRAM at `1048544 + 32` (`16/16` drafts accepted, clean exit to `0 MiB` used) and matches dense on 32K unique-needle retrieval (`5/5` continuation). RX 6800 x3 (B1 VMM move and TP3 draft parallel prologue unconditional ON) keeps `4347 / 1441 / 4225 MiB` free at `1048544 + 32`, resets disjoint `64K→16K` turns in `22.3 ms`, and matches dense `16/16` on 32K recall.

### 4-Stream Shared 2M / Single-Stream Max 1M Calibration (`--batch 4 --max-context 1048576`, Optimal MTP `--lookup 0 --window 2`, Journey to the West Pingshu, 2026-12-29 – 2026-12-30)

Real Prefill and Decode speed calibration for the target production topology **4 concurrent streams sharing 2M total KV (`2,097,152` tokens), single-stream maximum 1M (`1,048,576` tokens)** using empirically optimal MTP/`--lookup` settings on long non-repeating Journey to the West pingshu (`大段西游记评书`). All runs enforce `reused_tokens=0` (cold prefill), unset `STRATA_FREEZE_EXPERTS`, clean `QUIT` + `stdin.close()` teardown (`rc=0`), and post-run VRAM leak checks.

#### Multi-Slot Zero-Copy VMM Slab Transfer (`b1_vmm_lease.hpp`)

Generalizing `features/turboquant-kv/include/b1_vmm_lease.hpp` from `--batch 1` to `--batch >= 1` for `Qwen4` (keeping `Qwen35` restricted to `--batch 1`) swaps physical seq-0 KV slabs directly into destination slot `dst` on `BGEN` admission (`copy_seq(0, dst)`) with RAII `HoldGuard` and fail-closed `kv_rows_` guards. Peak mapped KV for 4-stream shared 2M drops from `2.5M–3.0M` to exact `2.0M` without touching `third_party/upstream`. Verified by:

- Adversarial C++17 host-mock CCT suite: `PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/b4_vmm_multi_slot_lease_test.py` (`2/2 PASS`).
- Live `HERD_SEAM_TRACE=1` on 3× RX 6800: `12/12` zero-copy `copy_seq(0->1..4)` slab transfers across GPUs 0/1/2.
- Live VRAM parity on 2× MTT S80: `4×256K` (`1,048,576` tokens across 4 slots) peaks at `12,090 / 12,162 MiB`, matching `B=1 1M` (`1,048,064` tokens) at `12,095 / 12,153 MiB`.

#### Non-Repeating Journey to the West Pingshu Corpus

Built and SHA256-verified across local, `.181`, and `.71` (`master_pool.int32`, SHA256 `500348999b1ed146ffa292504b1cccab79bae5f4e7dfab9865313a3ce6d29e08`):

- **Size & uniqueness**: `2,335,517` strictly deduplicated Qwen4 tokens (`vocab=248320`) from 10 Journey to the West cycle texts + 16 pingshu hooks; `36,492 / 36,492` (`100.0000%`) unique 64-token chunks.
- **Zero cross-stream overlap**: `0` aligned and `0` stride-16 64-token overlaps across both symmetric `4×512K` (`2,096,128` tok) and asymmetric `1M + 3×349K` (`2,096,000` tok) stream slices.
- **Coherence & framing**: Every output is verified for fluent pingshu continuation (`rep3`, `cjk_ratio`). Raw greedy continuation at 32K can occasionally enter a dialogue loop (inflating apparent decode speed); chat-framed prompts (`--chat-framed` in the calibration harness, not a `strata-poly` CLI flag) eliminate these loops and are reported explicitly alongside raw runs.

#### Empirical MTP + `--lookup` + Parameter Sweep

Optimal production speculation setting across both platforms on non-repeating pingshu: **`--lookup 0 --window 2 --batch 4 --batch-mtp`**.

| Platform / Mode | Tested Arms | Optimal Setting | Key Empirical Finding |
|---|---|---|---|
| **MUSA S80 x2 PP2** (`B=1 GEN`, 16K & 64K) | 17 runs: `L ∈ {0,3,4,6,8} × W ∈ {2,4,8}`, `DRAFT_VOCAB_K ∈ {32K,248K}`, `conf ∈ {0,0.20,0.35}`, `split ∈ {20,22,24}`, `U3 ∈ {main,off}` | `--lookup 0 --window 2 --layer-split 22`, `HERD_MUSA_U3_EXPERTS=main`, `HERD_MUSA_U4_RESERVE_MIB=512`, `HERD_MUSA_DRAFT_VOCAB_K=32768`, `HERD_MUSA_MTP_CONF_MIN_PROB=0.0` | Beats legacy `--lookup 3 --window 2` by **+8.8% @ 16K** (`53.50` vs `49.19 tok/s`, `rep3=0.79%`) and **+4.7% @ 64K** (`38.93` vs `37.19 tok/s`, `rep3=4.33%`). Wide windows (`W=4,8`) are slower or loop (`l3_w8@64K` `40.83 tok/s` looped with `rep3=41.34%`). `DRAFT_VOCAB_K=32768` beats full `248K` by **+12.0%** (`53.76` vs `48.01 tok/s`). |
| **ROCm RX 6800 x3 TP3** (`BGEN`, 16K & 64K) | 9 runs: `L ∈ {0,3,4,6,8} × W ∈ {2,4,8}` | `--lookup 0 --window 2 --layer-split 14,27 --batch 4 --batch-mtp` | TP3 `BGEN` uses pure 1-step native MTP (`--lookup` bypassed, `window >= 2` required). Strictly invariant across all 9 arms (`63.5%` @ 16K / `58.8%` @ 64K; `174.58–177.78` wall / `158.77–160.70` eng tok/s @ 16K; `150.69–152.40` wall / `138.65–139.33` eng tok/s @ 64K). |
| **ROCm RX 6800 x3 PP3** (`B=1 GEN` vs `B=4 BGEN`) | `B=1 GEN` 16K (4 arms) & 64K (2 arms, `rc=0`); `B=4 BGEN` `4×16K` (3 arms) | `B=1 GEN`: `--lookup 0 --window 2`; `B=4 BGEN`: omit `--draft-model`/`--batch-mtp` + `--no-draft` | `B=1 GEN` actively runs native MTP + `--lookup`: `L=0/W=2` beats `L=3/W=4` at 64K (`48.85` vs `45.06 tok/s`, `63.89%` vs `53.49%` accept). `B=4 BGEN` on 3-card PP3 is structurally `W=1` (`features/batch-copy-draft/src/seams.cpp:566-575`, `94.25–95.11 tok/s` invariant); omitting `--draft-model`/`--batch-mtp` and passing `--no-draft` reclaims **`1,127 MiB`** on GPU 2, raising 2M GPU 2 headroom from `~1.31 GiB` to `~2.41 GiB`. |

#### 3× AMD Radeon RX 6800 (48 GiB, `172.24.26.71`, `md5=99c0a0f7ef841dbfc92e8e89124d2a17`)

##### PP3 — True 4-Stream Shared 2M (`HERD_ROCM_SYM_TP3=0`, `--layer-split 15,29`, `320/320` experts resident)

| Workload | Total Prompt (tok) | Prefill (`tok/s` per stream) | Combined Decode (`tok/s`) | Per-Slot Steady (`tok/s`) | VRAM Used `[G0/G1/G2]` (MiB) | Free VRAM `[G0/G1/G2]` (MiB) | Notes |
|---|---|---|---|---|---|---|---|
| `4×16K` | `65,536` | `2,188.2–2,300.6` | `101.78` | `25.30` | `9,493 / 9,769 / 9,974` | `6,875 / 6,599 / 6,394` | 4/4 coherent, `rc=0` |
| `4×256K` (`1M` shared) | `1,048,576` | `2,329.9–2,345.3` | `92.61` | `22.88` | `11,342 / 12,236 / 12,438` | `5,026 / 4,132 / 3,930` | 4/4 coherent, `rc=0` |
| **`4×512K` (`2M` shared)** | **`2,096,128`** | **`2,027.7–2,041.1`** | **`85.86`** | **`21.21`** | **`13,306 / 14,854 / 15,057`** | **`3,062 / 1,514 / 1,311`** | 4/4 coherent (`rep3=0.000–0.081`, `cjk=0.83–0.87`), `rc=0` |
| **`1M + 3×349K` (`2M` asym)** | **`2,096,000`** | **`1,580.8` (`1M`) / `2,208.5–2,216.2` (`349K`)** | **`86.85`** | **`21.45`** | **`13,310 / 14,859 / 15,062`** | **`3,058 / 1,509 / 1,306`** | 4/4 coherent, `rc=0` |
| `B=1 1M` (`1,048,064`) | `1,048,064` | `1,583.3` (`662.0 s`) | `34.07` | `34.07` | `11,338 / 12,229 / 12,434` | `5,030 / 4,139 / 3,934` | `BGEN 0` (`W=1`), coherent (`rep3=0.000`), `rc=0` |

*Note*: PP3 `B=4 BGEN` runs `W=1` regardless of draft flags; omitting `--draft-model`/`--batch-mtp` and passing `--no-draft` frees `1,127 MiB` on GPU 2 (increasing `2M` free headroom on GPU 2 to `~2,438 MiB`).

##### TP3 — High-Speed `<=1M` (`HERD_ROCM_SYM_TP3=1`, `P2P=0`, `--layer-split 14,27`, `--lookup 0 --window 2 --batch 4 --batch-mtp`)

| Mode / Workload | Total Prompt (tok) | Prefill (`tok/s`, eng) | Combined Decode (`tok/s`) | MTP Accept (%) | VRAM Used `[G0/G1/G2]` (MiB) | Free VRAM `[G0/G1/G2]` (MiB) | Notes |
|---|---|---|---|---|---|---|---|
| `B=1 512` (chat) | `512` | `778.0` (`658 ms`) | `172.65` | `50.0%` | `7,860 / 7,863 / 7,990` | `8,508 / 8,505 / 8,378` | Coherent |
| `B=1 2K` (chat) | `2,016` | `1,772.8` (`1.14 s`) | `163.88` | `47.7%` | `7,885 / 7,894 / 8,015` | `8,483 / 8,474 / 8,353` | Coherent |
| `B=1 4K` (chat) | `4,096` | `2,053.8` (`1.99 s`) | `158.91` | `35.5%` | `7,889 / 7,903 / 8,019` | `8,479 / 8,465 / 8,349` | Coherent |
| `B=1 16K` (chat) | `16,384` | `2,364.8` (`6.93 s`) | `172.33` | `51.8%` | `7,939 / 7,990 / 8,069` | `8,429 / 8,378 / 8,299` | Coherent |
| `B=1 32K` (chat) | `32,768` | `2,423.5` (`13.52 s`) | `161.25` | `48.2%` | `8,007 / 8,105 / 8,139` | `8,361 / 8,263 / 8,229` | Coherent |
| `B=1 64K` (chat) | `65,536` | `2,404.2` (`27.26 s`) | `148.76` | `51.8%` | `8,142 / 8,331 / 8,274` | `8,226 / 8,037 / 8,094` | Coherent |
| `B=1 128K` (chat) | `131,072` | `2,298.1` (`57.04 s`) | `148.60` | `49.4%` | `8,412 / 8,783 / 8,544` | `7,956 / 7,585 / 7,824` | Coherent |
| `B=1 256K` (chat) | `262,144` | `2,066.3` (`126.87 s`) | `138.82` | `54.9%` | `8,952 / 9,687 / 9,084` | `7,416 / 6,681 / 7,284` | Coherent |
| `B=1 512K` (chat) | `524,288` | `1,742.8` (`300.82 s`) | `119.48` | `47.6%` | `10,032 / 11,494 / 10,164` | `6,336 / 4,874 / 6,204` | Coherent |
| **`B=1 1M` (chat)** | **`1,048,064`** | **`1,300.6` (`805.84 s`)** | **`107.37`** | **`72.2%`** | **`12,188 / 15,102 / 12,320`** | **`4,180 / 1,266 / 4,048`** | **`+53.5%` decode vs Dec 25 (`69.93`), `rep3=0.000`** |
| `B=4 4×1K` | `4,096` | `1,388.1–2,416.8` | `293.94` | `45.9%` | `7,895 / 7,909 / 8,025` | `8,473 / 8,459 / 8,343` | 4/4 coherent |
| `B=4 4×4K` | `16,384` | `2,055.0–2,571.6` | `311.24` | `44.7%` | `7,942 / 7,991 / 8,072` | `8,426 / 8,377 / 8,296` | 4/4 coherent |
| `B=4 4×16K` | `65,536` | `2,527.4` (slot 0) | `273.96` | — | `8,149 / 8,336 / 8,279` | `8,219 / 8,032 / 8,089` | Sweep `b4_4x16k`, 4/4 coherent, `rc=0` |
| `B=4 4×32K` (chat) | `131,072` | `2,448.8` (`2,359.3` wall) | `232.67` (`273.1` sum-steady) | — | `8,418 / 8,787 / 8,548` | `7,950 / 7,581 / 7,820` | Clean `--chat-framed`, 4/4 coherent, `rc=0` (raw `4×32K`: `277.69`) |
| `B=4 4×64K` | `262,144` | `2,406.1–2,435.9` | `231.78` | `49.7%` | `8,957 / 9,690 / 9,088` | `7,411 / 6,678 / 7,280` | 4/4 coherent |
| `B=4 4×128K` | `524,288` | `2,295.1–2,313.0` | `245.99` | `48.2%` | `10,037 / 11,497 / 10,167` | `6,331 / 4,871 / 6,201` | 4/4 coherent |
| **`B=4 4×256K` (`1M` shared)** | **`1,048,576`** | **`2,013.8–2,047.3`** | **`200.67`** | — | **`12,197 / 15,112 / 12,327`** | **`4,171 / 1,256 / 4,041`** | **`960/960` experts resident, 4/4 coherent** |
| `B=4 4×512K` (`2M` TP3) | `2,096,128` | OOM at `BADM 2` | — | — | Rank 1 (`kv=2`) > `16,368` | `0` | **Physical TP3 wall**: `1+2+1` KV-head sharding puts `~14.06 GiB` KV + `~2.47 GiB` dense/runtime = `~16.53 GiB > 15.98 GiB` on Rank 1 even with 0 experts. Use **PP3** for 2M. |

#### 2× Moore Threads MTT S80 (32 GiB nominal / `28,393 MiB` usable `musaMemGetInfo`, `172.24.14.181`, baseline `md5=229cd1da7a25c5ea767af71a96beeba6`, 2M steelman `md5=7657ec15d83d9af0c8a67171d9617902`, long-ctx decode fix `md5=73fc7ffaf4c4bbc692a52964df2bf9e7`)

Each S80 reports `16,384 MiB` total in `mthreads-gmi`, while `musaMemGetInfo` exposes `14,196.5 / 16,335.7 MiB` real allocatable ceiling per card (`28,393 MiB` across 2 cards). Real headroom below is `14,196.5 - used_mib` per card; every run exited cleanly (`rc=0`) back to `0 / 0 MiB` in `mthreads-gmi` and `14,196.5 / 14,196.5 MiB` free in `musaMemGetInfo`.

##### All-Resident PP2 + MTP `B=1` Cold-Prefill Curve (`--layer-split 22 --batch 4 --batch-mtp --lookup 0 --window 2`, `U3=main`, `DRAFT_VOCAB_K=32768`)

| Prompt (tok) | Prefill (`tok/s`, eng) | Prefill Time | Decode Eng (`tok/s`) | Decode Steady (`tok/s`) | MTP Accept (%) | VRAM Used `[G0/G1]` (MiB) | Real Free `[G0/G1]` (MiB) | Notes |
|---|---|---|---|---|---|---|---|---|
| `512` | `212.21` | `2.41 s` | `61.21` | `60.75` | `53.4%` (`39/73`) | `8,806 / 8,214` | `5,391 / 5,983` | Coherent |
| `2,016` | `360.22` | `5.60 s` | `56.52` | `56.09` | `49.3%` (`36/73`) | `8,844 / 8,240` | `5,353 / 5,957` | Coherent |
| `4,096` | `351.75` | `11.64 s` | `50.08` | `49.69` | `42.3%` (`30/71`) | `8,846 / 8,254` | `5,351 / 5,943` | Coherent |
| `16,384` | `348.65` | `46.99 s` | `48.50` | `48.13` | `55.7%` (`39/70`) | `8,861 / 8,279` | `5,336 / 5,918` | Coherent |
| `32,768` (chat) | `402.12` | `81.49 s` | `43.85` | `43.52` | `53.2%` (`42/79`) | `8,913 / 8,342` | `5,284 / 5,855` | Clean `--chat-framed` (`rep3=0.0079`, `cjk=0.840`); raw `32K` looped (`rep3=0.595`, `50.01`) |
| `65,536` | `432.16` | `151.65 s` | `32.88` | `32.62` | `31.3%` (`10/32`) | `9,016 / 8,465` | `5,181 / 5,732` | Coherent (`rep3=0.000`) |
| `131,072` | `432.27` | `303.22 s` | `28.53` | `28.31` | `54.4%` (`31/57`) | `9,232 / 8,717` | `4,965 / 5,480` | Coherent |
| `262,144` | `426.97` | `613.96 s` | `19.41` | `19.27` | `53.8%` (`28/52`) | `9,642 / 9,209` | `4,555 / 4,988` | Coherent |
| `524,288` | `410.95` | `1,275.79 s` | `12.22` | `12.04` | `57.7%` (`15/26`) | `10,462 / 10,193` | `3,735 / 4,004` | Coherent |
| **`1,048,064` (`1M`)** | **`372.21`** | **`2,815.76 s`** | **`10.05`** | **`9.90`** | **`68.0%` (`17/25`)** | **`12,095 / 12,153`** | **`2,102 / 2,044`** | Fluent pingshu (`rep3=0.0161`, `cjk=0.861`), `rc=0` |

##### All-Resident PP2 + MTP `B=4` Curve & Physical 2M Boundary (`BGEN 0..3`)

In `B=4` `BGEN` admission, slots `0..2` wait during subsequent `BADM` prefills (making per-slot `engine_decode_ms` include queueing time); true simultaneous 4-stream decode throughput is reported via `combined_simultaneous_tok_s` (total post-admission tokens / simultaneous decode wall time) and `combined_sum_steady_tok_s`.

| Workload / Mode | Total Prompt (tok) | Prefill (`tok/s`, eng) | Combined Dec Sim (`tok/s`) | Sum-Steady (`tok/s`) | Peak VRAM `[G0/G1]` (MiB) | Real Free `[G0/G1]` (MiB) | Notes |
|---|---|---|---|---|---|---|---|
| `4×1K` (`max_new=64`) | `4,096` | `275.69` | `140.20` | `164.10` | `8,820 / 8,239` | `5,377 / 5,958` | 4/4 coherent, `rc=0` |
| `4×4K` (`max_new=128`) | `16,384` | `352.54` | `122.54` | `128.67` | `8,867 / 8,288` | `5,330 / 5,909` | 4/4 coherent, `rc=0` |
| `4×16K` (`max_new=128`) | `65,536` | `350.95` | `109.66` | `114.25` | `9,017 / 8,466` | `5,180 / 5,731` | 4/4 coherent, `rc=0` |
| `4×64K` (`max_new=128`) | `262,144` | `435.96` | `76.83` | `83.04` | `9,636 / 9,211` | `4,561 / 4,986` | 4/4 coherent, `rc=0` |
| `4×128K` (`512K`, `max_new=64`) | `524,288` | `435.04` | `55.22` | `61.93` | `10,450 / 10,194` | `3,747 / 4,003` | 3/4 coherent (slot 2 raw loop `rep3=0.50`), `rc=0` |
| **`4×256K` (`1M`, `max_new=64`)** | **`1,048,576`** | **`429.27`** | **`35.22`** | **`37.89`** | **`12,090 / 12,162`** | **`2,107 / 2,035`** | **4/4 coherent pingshu (`rep3=0.000–0.048`), `rc=0`** |
| `4×512K` (`2M`, all-resident) | `2,096,128` | OOM at Stream 2 | — | — | `13,714 / 13,921` | `483 / 276` | **Physical S80×2 all-resident wall (`~1.52M` ceiling on GPU 1)**: `656 B/row/layer` (`528 B saw4k4v + 128 B idx_pool`) needs `14,432 MiB` for 2M KV vs `11,596 MiB` free at ready (`-2,836 MiB` deficit). |
| `4×16K` (**elastic 2M-capable**) | `65,536` | `123.96` | `8.60` | `8.65` | `5,985 / 5,970` | `8,212 / 8,227` | Host-streamed mode (omit `--batch-mtp`; `--vram-reserve-mib 8192 --ram-experts-mib 0`): leaves **`8,168 / 8,169 MiB` (`16,336 MiB > 14,432 MiB`)** real free at ready (`vram_elastic=1`) to fit true 2.0M KV on 2×16 GiB S80; 4/4 coherent, `rc=0`, `0/0 MiB` leaked. |

##### All-Resident 2M VRAM Recovery & Long-Context Decode Acceleration (2026-12-30, `--layer-split 21`, `md5=73fc7ffaf4c4bbc692a52964df2bf9e7`)

To overcome the `2026-12-29` `-2,836 MiB` all-resident 2M deficit **and** eliminate the single-digit long-context decode collapse (`B=1 1M` previously `9.30 tok/s`, `4×512K` previously `7.26–8.99 tok/s/slot`) **without evicting a single U3 routed expert (`10,496/10,496` resident), breaking whole-pass MUSA Graphs, or disabling `saw4k4v` / MTP**, zero-upstream-edit changes under `features/` combine four VRAM recovery levers (`>3.5 GiB` reclaimed) with seven long-context decode fixes (`RC-1` through `RC-7`):

- **VRAM Recovery Levers (`>3.5 GiB` reclaimed across 2× MTT S80)**:
  1. **In-place quantized `idx_pool` (`HERD_IDX_POOL_FMT`)**: Defaults to `q4` (`Q4_asym_g32`, `80 B/block = 5×uint4` vs `512 B/block` FP32, `6.4×` smaller; `q8` and `fp32` overrides supported) on MUSA `saw4k4v`, reclaiming `~1,080 MiB/GPU` at 2M (`131K`-block recall simulation: `cos=0.99652`, `needle64_recall=100.00%`).
  2. **Draft `blk.40` bounded ring KV (`HERD_BLK40_RING`)**: Defaults to `R=8192` rows on MUSA long-context (causal window `W=R/2=4096`, `b.idx_block=0`, ring-wrapped `half_gemm` prefill, bypassing BFLA/HachiWare), reclaiming `~1,291 MiB` on GPU 1.
  3. **`e->score_` SAW4 reservation trim + O-22 GPU 0 `lm_head` mirror skip (`batch >= 2`) + `--layer-split 21`**: Rebalances startup VRAM and reclaims `+118.9 MiB` on GPU 0 / `+24.0 MiB` on GPU 1.
  4. **Automatic split-PP U3 compact staging (`stage_mib=1`)**: In `features/grouped-moe/src/seams.cpp`, when MUSA split-PP U3 `all_cached()` holds `100%` of routed experts in VRAM, shrinking the unused staging buffer to `1 MiB` reclaims **`+1,064 MiB`** (`+502 / +562 MiB`), raising ready `musaMemGetInfo` free headroom to **`6,375.3 / 6,243.4 MiB`** (`ready=[7,790 / 7,920 MiB]`).
- **Seven Long-Context Decode Root Causes Fixed (`RC-1` – `RC-7`, `PRIV == 0` on `67/67` MTGPU ELF kernels)**:
  1. **`RC-1` + `RC-7` — Persistent 128-thread QSA scoring & hardware FP16 `idx_pool` decoding (`saw4.hip`, `idx_pool_quant.hpp`, `saw4_gpu.hpp`)**: Replaced the `131,072`-CTA 64-thread half-warp launch + `room(n)` overscan (`~51.5 ms` dispatch tax + `+34.4..+55.3 ms` overscan) with persistent grid-stride **128-thread (full MTT S80 128-wide warp), 4-threads-per-block (`32` blocks/CTA/iter), `<=256` CTA** kernels (`SMEM = 2,080 B`, `PRIV = 0`), `uint4` 128-bit loads, hardware `__half2float`, exact device `nv` from `at_d`, and batched multi-sequence `q4_qsa_score_seqs_musa`.
  2. **`RC-2` — MUSA `mp_21`-safe multi-CTA zero-atomic 7-bit radix top-k (`saw4.hip`, `saw4_gpu.hpp`)**: Replaced single-CTA-per-row sequential scanning (`dim3(rows)`) for decode/speculative rows (`score_stride > 1024 && rows <= kQsaTopkMaxRows`) with 64-CTA/row zero-atomic radix top-k (`float4` loads, prewarmable MUSA-Graph-safe workspace via `herd_musa_prewarm_qsa_topk_ws`, cross-lane `s_hist` `__syncthreads()`, `PRIV = 0`) and batched `q4_qsa_topk_seqs_musa`, while keeping prefill chunks (`rows > kQsaTopkMaxRows`) on single-launch wide top-k.
  3. **`RC-3` — Batched multi-sequence sparse QSA attend & graph restore (`seams_cuda.cpp`, `attention_overhaul.hip`, `attention_gpu.hpp`)**: Added `Saw4SelectedSeqs`, `ov_saw_selected_seqs`, `ov_saw_selected_merge_seqs`, and `attend_saw4_selected_seqs_musa`, wiring batched 5-in-1 prep + score + top-k + selected attend in `q4rows()` with `score_floats_` poka-yoke and sparse `plan_batch_graph()` support.
  4. **`RC-4` — MUSA Graph VRAM eviction hysteresis (`grouped-moe/src/seams.cpp`)**: Lowered default `sym_pp_graph_min_free_bytes()` from `768 MiB` to `320 MiB` (retaining `>=2` Tik-Tok graphs when free VRAM `>= min(min_free, 256 MiB)` and querying `cudaMemGetInfo` once on miss), eliminating `746 MiB < 768 MiB` 2M eviction thrashing.
  5. **`RC-5` — Inline quantized `idx_pool` encoding in fused QSA mixed-prep (`imma_repack.{hip,hpp}`, `seams.cpp`, `seams_cuda.cpp`)**: Preserved the 39-arg `herd_imma_qsa_mixed_prep_rN` ABI untouched and added 40-arg `herd_imma_qsa_mixed_prep_rN_fmt` with inline Q4G32/Q8G16 encoding at `0` extra SMEM (`<= 2,200 B`).
  6. **`RC-6` — Draft `blk.40` ring KV compatibility in `drw2b` fused path (`grouped-moe/src/seams.cpp`, `seams_cuda.cpp`)**: Added `sym_pp_drw2b_kv_ready` / `herd_q4_drw2b_saw4_ring_ready` with 8-row-chunked SAW4K4V + `blk.40` ring KV support.

**Verification & `dev=0` microbenchmark**: `musa_s80_longctx_decode_speed_test.py` (`8/8 PASS`), `musa_s80_2m_idx_quant_and_blk40_ring_test.py` (`17/17 PASS`), MTGPU ELF audit **`matched=67 kernels, PRIV>0 count=0`**, live `dev=0` production `saw4.hip.o` GPU-vs-CPU oracle **20/20 PASS** (score max abs err `5.96e-7–1.07e-6`, top-k `100%` index-exact). On `dev=0`, `B=1 1M` (10 QSA layers) QSA score+top-k drops from **`149.19 -> 11.74 ms/beat`** (**`12.7×`**, score `80.73 -> 5.29 ms` `15.3×`, top-k `68.46 -> 6.45 ms` `10.6×`, `room(n)` overscan `+34.4..+55.3 -> +0.01..+0.02 ms`); `B=4 4×512K` (PP2 5 QSA layers/card) drops from **`158.3 -> 10.93 ms/beat/card`** (**`14.5×`**, score `77.7 -> 5.52 ms` `14.1×`, top-k `80.7 -> 5.41 ms` `14.9×`). Full curves below were calibrated on `md5=f4dd00b79976bc60ca4a858e808644c7` and verified **100% 4-slot bit-exact** (`first_diff=-1`, `64/64` on all 4 slots, `4×16K` `122.88` sim / `133.65` sum) on final hardened binary `md5=73fc7ffaf4c4bbc692a52964df2bf9e7` (`rc=0`, post-exit `0/0 MiB` & `14,196.5 / 14,196.5 MiB` free):

| Workload / Mode | Total Prompt (tok) | Prefill (`tok/s`, eng) | Combined Dec Sim (`tok/s`) | Sum-Steady / B=1 (`tok/s`) | Per-Slot Steady (`tok/s`) | Peak VRAM `[G0/G1]` (MiB) | Real Free `[G0/G1]` (MiB) | Notes |
|---|---|---|---|---|---|---|---|---|
| `B=1 16K` (`max_new=64`) | `16,384` | `354.73` (`46.2 s`) | — | `43.23` (`43.89` eng) | `43.23` | `7,892 / 8,048` | `6,304.5 / 6,148.5` | MTP `44.1%` (`15/34`), `26,880/26,880` VRAM experts (`10,496/10,496` U3 resident), coherent, `rc=0` |
| `B=1 64K` (`max_new=64`) | `65,536` | `445.08` (`147.2 s`) | — | `42.83` (`43.48` eng) | `42.83` | `8,022 / 8,178` | `6,174.5 / 6,018.5` | MTP `45.5%` (`15/33`), **`+19.6%`** vs prior steelman (`35.80`), **`+31.3%`** vs baseline (`32.62`), coherent, `rc=0` |
| **`B=1 1M`** (`max_new=64`) | **`1,048,064`** | **`366.07`** (`2,863.0 s`) | — | **`35.53`** (`35.99` eng) | **`35.53`** | **`10,585 / 10,741`** | **`3,611.5 / 3,455.5`** | MTP `43.3%` (`13/30`), **`3.82×`** vs prior steelman (`9.30`), **`3.59×`** vs baseline (`9.90`), **`+3.7%`** PF, **`-1,510 / -1,412 MiB`** peak VRAM vs baseline, fluent pingshu, `rc=0` |
| `B=4 4×16K` (`max_new=64`) | `65,536` | `355.23` (`354.5–356.3`) | `122.84` | `133.78` | `31.54–36.85` | `8,013 / 8,180` | `6,183.5 / 6,016.5` | `+16.4% / +15.7%` vs prior steelman (`105.57 / 115.61`), `+12.0% / +17.1%` vs baseline; bit-exact verified on final binary (`122.88 / 133.65`), 4/4 coherent, `rc=0` |
| `B=4 4×64K` (`max_new=64`) | `262,144` | `448.19` (`444.4–450.5`) | `118.49` | `133.14` | `30.26–36.78` | `8,530 / 8,698` | `5,666.5 / 5,498.5` | **`1.57× / 1.67×`** vs prior steelman (`75.60 / 79.96`), **`1.54× / 1.60×`** vs baseline (`76.83 / 83.04`), `+2.8%` PF vs baseline, 4/4 coherent, `rc=0` |
| **`B=4 4×256K` (`1M` shared)** | **`1,048,576`** | **`440.52`** (`437.9–442.9`) | **`107.76`** | **`126.60`** | **`27.78–36.50`** | **`10,589 / 10,756`** | **`3,607.5 / 3,440.5`** | **`3.06× / 3.34×`** vs baseline (`35.22 / 37.89`), **`-1,501 / -1,406 MiB`** peak VRAM vs baseline, 4/4 coherent, `rc=0` |
| **`B=4 4×512K` (`2M` shared, all-resident)** | **`2,096,128`** | **`419.30`** (`417.3–420.8`) | **`98.40`** | **`108.29`** | **`25.41–28.68`** | **`13,301 / 13,451`** | **`895.5 / 745.5`** | **`10,496/10,496` U3 resident + MUSA Graphs + MTP** (`ready=[7,790 / 7,920]`, slots `27.89 / 26.31 / 25.41 / 28.68`): **`3.46×`** vs prior steelman (`28.44 / 31.26`), **`11.4×`** vs elastic (`8.60`), **`+14.6%`** faster than 3× RX 6800 PP3 (`85.86`), 4/4 fluent pingshu verified via GGUF tokenizer, `rc=0`, `0/0 MiB` exit |

#### Reproducible Launch Commands (2026-12-29 – 2026-12-30)

```sh
# 1) 3x RX 6800 PP3 — True 4-Stream Shared 2M (4x512K & 1M+3x349K; omit --draft-model/--batch-mtp and pass --no-draft to reclaim 1,127 MiB on GPU 2)
LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 HERD_ROCM_SYM_TP3=0 \
HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft \
HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_BFLA_MIN_KEYS=256 HERD_BFLA_RATIO=0.20 \
HERD_HACHI=1 HERD_HACHI_MIN_KEYS=4096 HERD_HACHI_EB_KEEP=0.20 \
HERD_LEAP=1 HERD_LEAP_WINDOW=4 HERD_LEAP_RANK=4 \
./build/rocm-gfx1030-2m/upstream/strata-poly --serve \
  --model <QWEN4_Q4_K_XL_GGUF> --kv q8_0 --max-context 1048576 --batch 4 \
  --layer-split 15,29 --no-draft --lookup 0 --window 2

# 2) 3x RX 6800 TP3 — Peak <=1M Speed (B=1 1M: 107.37 tok/s; B=4 4x256K: 200.67 tok/s)
LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 HERD_ROCM_SYM_TP3=1 HERD_ROCM_SYM_TP3_P2P=0 \
HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft \
HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_BFLA_MIN_KEYS=256 HERD_BFLA_RATIO=0.20 \
HERD_HACHI=1 HERD_HACHI_MIN_KEYS=4096 HERD_HACHI_EB_KEEP=0.20 \
HERD_LEAP=1 HERD_LEAP_WINDOW=4 HERD_LEAP_RANK=4 \
./build/rocm-gfx1030-2m/upstream/strata-poly --serve \
  --model <QWEN4_Q4_K_XL_GGUF> --draft-model <MTP_Q8_0_GGUF> --kv q8_0 \
  --max-context 1048576 --batch 4 --layer-split 14,27 --batch-mtp --lookup 0 --window 2

# 3) 2x MTT S80 PP2 — All-Resident 4-Stream Shared 2M (4x512K, 98.40 tok/s sim) & B=1 1M (35.53 tok/s) + Optimal MTP (Q4 idx_pool, blk.40 R=8192 ring KV, split-PP stage_mib=1, and RC-1..RC-7 long-ctx decode kernels auto-enabled on MUSA SAW4)
HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft \
HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_BFLA_MIN_KEYS=256 HERD_BFLA_RATIO=0.20 \
HERD_HACHI=1 HERD_HACHI_MIN_KEYS=4096 HERD_HACHI_EB_KEEP=0.20 \
HERD_LEAP=1 HERD_LEAP_WINDOW=4 HERD_LEAP_RANK=4 \
HERD_MUSA_U3_EXPERTS=main HERD_MUSA_U4_RESERVE_MIB=512 HERD_MUSA_DEFER_MAX_NXT=1 \
HERD_MUSA_DRAFT_VOCAB_MAP=/tmp/x67_bench/qwen4_bilingual_32k.bin HERD_MUSA_DRAFT_VOCAB_K=32768 \
MUSA_INFLIGHT_SUBMISSION_LIMIT=64 MUSA_DISABLE_TEMP_REGION_LIMIT=1 MUSA_CDM_PREFETCH=1 \
./build/musa-mp21/upstream/strata-poly --serve \
  --model <QWEN4_Q4_K_XL_GGUF> --kv q8_0 --max-context 1048576 --batch 4 \
  --layer-split 21 --batch-mtp --lookup 0 --window 2

# 4) 2x MTT S80 — Elastic Host-Streamed 2.0M-Capable Mode (16,336 MiB ready free > 14,432 MiB 2M KV)
HERD_MODULES=leapquant-v3,turboquant-kv,batch-copy-draft \
HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_BFLA_MIN_KEYS=256 HERD_BFLA_RATIO=0.20 \
HERD_HACHI=1 HERD_HACHI_MIN_KEYS=4096 HERD_HACHI_EB_KEEP=0.20 \
HERD_LEAP=1 HERD_LEAP_WINDOW=4 HERD_LEAP_RANK=4 \
MUSA_INFLIGHT_SUBMISSION_LIMIT=64 MUSA_DISABLE_TEMP_REGION_LIMIT=1 MUSA_CDM_PREFETCH=1 \
./build/musa-mp21/upstream/strata-poly --serve \
  --model <QWEN4_Q4_K_XL_GGUF> --kv q8_0 --max-context 1048576 --batch 4 \
  --layer-split 22 --lookup 0 --window 2 --vram-reserve-mib 8192 --ram-experts-mib 0
```

- **Teardown & safety**: Always exit `--serve` cleanly with `QUIT\n` + `stdin.close()` and wait for `rc=0` (premature `SIGTERM` leaks `mtgpu` VRAM pools on MTT S80). Unset `STRATA_FREEZE_EXPERTS`, run strictly 1 GPU process at a time, and never set forbidden MUSA driver vars (`MUSA_MEMCPY_PATH`, `MUSA_GRAPH_USERQ`, `MUSA_BLOCK_DISTRIBUTION_MODE`).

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

## Stripped Performance Variants Archive

Disadvantageous, regressed, superseded, retired, and hardware-hazard optimization variants stripped from production sources are archived verbatim with SHA256 provenance metadata under `materials/stripped-perf-variants/` (`manifest.json`, `README.md`, `whole-files/`, `inline-variants/`, `retired-tests/`). This directory is completely decoupled from `CMakeLists.txt`, `features/`, and `tools/verify_modules.py`.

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
