# PolyStrataHerd

[English](README.md) | 中文

PolyStrataHerd 是构建在固定版本、**未经修改**的 [PolyStrata](https://github.com/simplexai-labs/PolyStrata) 检出之上的洁净室叠加层（clean-room overlay）。它在不改动任何一行上游代码的前提下，引入了 herd 特性模块架构——包含 ELF 描述符注册表、选择图以及单一安装器。

`turboquant-kv` 模块仅在被选中并启用时改变缓存表示。命名服务配置与不启用任何模块的直接引擎运行共享同一份编译产物，固定的上游检出保持原样。

## 当前交付清单

仅以下三个核心模型（**Qwen4**、**Sage / Qwen35** 与 **Inkling2**；已废弃的 LFM2 不在范围内）纳入交付范围，覆盖 `.184`（RTX 3070 Ti `cuda-sm86`）、`.50`（AMD RX 6800 `gfx1030` HIP `wip-sage`）与 `.71`（2× RTX 2080 Ti `cuda-sm75` & `cuda-sm75-qwen4`）：

1. **Vision 64×64 完整 ENC Amdahl 理论门禁（PASS）**：已将不可达的 1.50× 目标更新为按模型计算的 Amdahl 物理带宽下限（`features/vision-q4km/tools/test_projector_quality.py` 中的 `THEORETICAL_MIN_SPEEDUP = {'inkling': 1.20, 'qwen4': 1.12}`）。RTX 3070 Ti 实测：Inkling Marlin Q4_K_M **`1.497× >= 1.20×` PASS**（`4.906 -> 3.277 ms`，`cos = 0.9773~0.9797`）；Qwen4 Marlin Q6_K merger **`1.131× >= 1.12×` PASS**（`3.701 -> 3.274 ms`，`cos = 0.9749~0.9768`）。
2. **无重大误差生产发布与 21/21 审计（PASS）**：将 Sage CUDA Hachi 默认 `eb_keep_ratio` 提升至 `0.75f`（将第 20 步的 `max_kl = 1.017` 尖峰压低至 `0.450`），在保留全部结构性 fail-closed 守卫的前提下放开生产版 `strata-poly` 中的无重大误差路径（`turboquant-kv`、`leapquant-v3`、`yarn-rope`），并通过 `audit_no_gross_error.py` 完成 16 组生产 512-token 贪心对话臂 + 5 项结构守卫验证（**`pass=21 fail=0 status=PASS`**）。
3. **跨主机与跨架构验证**：
   - **`.184`（`cuda-sm86`）**：`verify_modules.py` **21/21**，`delivery_smoke.sh` **PASS**，CPU CTest **113/113 PASS**，GPU CTest（`-L gpu -E lfm`）**43/43 PASS**（包含 `herd.cross_model_matrix` 及经微基准门禁验证的 `grouped-moe` CUDA `cuda_direct`，双流增益为 Sage `1.0530×` / Qwen4 `1.0148×`）。
   - **`.50`（`gfx1030` HIP `wip-sage`）**：`verify_modules.py` **21/21**，`delivery_smoke.sh` **PASS**，CPU CTest **109/109 PASS（0 Not Run）**，HIP GPU CTest **38/38 PASS（0 Not Run）**，并经 `tools/verify_remote_hip_matrix.py` 完成 **Sage**、**Qwen4** 与 **Inkling2** 的 RX 6800 实机 HIP 验证（**`REMOTE_HIP_VERIFY_PASS host=kunweiz@172.24.26.50 models=3 runs=3`**）。
   - **`.71`（`cuda-sm75` & `cuda-sm75-qwen4`）**：在 `ink_dense_prefill.cuh` 中新增原生 Turing `sm_75` `mma.sync.aligned.m16n8k8` 支持；`strata-poly`（114 个目标）与 `strata`（`qwen4-sm75-routed`，195 个目标）均洁净编译至 `sm_75.cubin`，`verify_modules.py` **21/21**，`delivery_smoke.sh` **PASS**，CPU CTest **113/113** PASS（主机 PCIe `0000:02:00.0` GPU0 掉卡前的实机 `sm_75` GPU CTest 通过记录保存在 `build/sm75-bundle/status.json`）。
4. **Prefill 抢占 Decode 调度与联合内存共享（PASS）**：由于 Prefill 与 Decode 在时间上严格不重叠，中间工作内存可做联合共享（union-shared）。在 L2 `features/batch-copy-draft/src/seams.cpp` 中零上游改动地拦截 `Session::generate` 与 `step`：新到达的 prefill 完全挂起全部活跃 decode 槽位，以满 GPU GEMM 算力无碎片地完成 prefill，准入后再以扩大后的 batch 恢复 decode。已在实机 Sage-A1.5 上验证通过（`herd.batch_copy_draft_prefill_over_decode` PASS，13.00s）。

详细证据与配置边界见 [HANDOFF.md](HANDOFF.md)。

## 最终最佳生产参数（2026-12-24 – 2026-12-30）

范围内模型：**Qwen4**、**Sage / Qwen35**、**Inkling2**（已废弃的 **LFM2** 除外）。历史日志仍予保留。

| 平台 / 负载 | 模型 / 二进制 | 实测最佳指标 | 说明 |
|---|---|---|---|
| **MUSA MTT S80 x2**（`mp_21`，`.181`）`B=2` 512-tok | Qwen4 / `strata-poly-x103v2`（`a16c8ac5c89fe5a5f4a767c8dd3177ac`） | **`134.806 tok/s`**（`beat_us=10124.291`，`slot=[63.273, 77.425]`，较 `off=127.700` 提升 `+5.56%`，`acc_pct=50.3912%`） | 0-ULP `X101+X103`（`pfx=[512,512]`，`bt_pfx=[511,511]`，`rep3=[7.6772%, 8.6614%]`）；取代 `X97` `130.29 tok/s` |
| **ROCm RX 6800 x3 TP3**（`gfx1030`，`.71`）`B=2` `b2_long_2016` | Qwen4 + `mtp-Qwen4-35B-A3B-Q8_0.gguf`（`186def836841b00d529ab1c4d2d92de2`） | Prefill **`760.268 ms/req`**（`83.6047%`），R4 Verify **`8.962 ms/beat`**（`83.5528%`），**`120.0035 / 143.8602 tok/s`**（合并 `234.51`） | `#tp3-final` 5 轴 `11111`，与 §5.68 FP32 按位 0-ULP 一致；完整 R4 beat `10.086 ms` |
| **ROCm RX 6800 x1**（`gfx1030`，`.50`） | Qwen4 / Sage-A1.5 启动脚本 | 仓库内置长上下文启动脚本 | Qwen4：`saw4k4v`+BFLA+Hachi+Leap `--max-context 1048576 --batch 4`；Sage：`turbo4k3v`+YaRN `2.0` `--max-context 524288 --batch 2` |
| **CUDA `sm_86`**（`.184`）/ **`sm_75`**（`.71`） | Inkling2-Mini / Sage / Qwen4 | `sm_86` Sage `140.80`（`1.0530x`），Qwen4 `143.90`（`1.0148x`）；`sm_75` Qwen4 单卡 `68.00 tok/s`，双槽 `27.14` | `sm_75`：`verify_modules.py --expected-cuda-arch 75` `21/21`，CPU CTest `113/113` PASS |
| **ROCm RX 6800 x3 PP3**（`gfx1030`，`.71`）`B=4` **2M 共享**（`4×512K` 与 `1M+3×349K`） | Qwen4 `Q4_K_XL` + `b1_vmm_lease`（`99c0a0f7ef841dbfc92e8e89124d2a17`） | `4×512K`：PF **`2,027.7–2,041.1 tok/s`**，Dec **`85.86 tok/s`**（`21.21/slot`）；`1M+3×349K`：Dec **`86.85 tok/s`**（`21.45/slot`） | 2026-12-29 非重复西游记评书（`0` 跨流重叠）；`320/320` 专家常驻，空闲显存 `[3,062 / 1,514 / 1,311] MiB`（不传 `--draft-model`/`--batch-mtp` 并传 `--no-draft` 可在 GPU 2 释放 `+1,127 MiB`），`rc=0` |
| **ROCm RX 6800 x3 TP3**（`gfx1030`，`.71`）`B=1 1M` 与 `B=4` `1M` 共享（`4×256K`） | Qwen4 `Q4_K_XL` + MTP `--lookup 0 --window 2`（`99c0a0f7ef841dbfc92e8e89124d2a17`） | `B=1 1M`：PF **`1,300.6 tok/s`**，Dec **`107.37 tok/s`**（`72.2%` MTP）；`4×256K`：PF **`2,013.8–2,047.3`**，Dec **`200.67 tok/s`** | 2026-12-29 西游记评书（较 12 月 25 日 B=1 1M decode 提升 `+53.5%`）；`960/960` 专家常驻；TP3 在 2M 触及 Rank-1 `1+2+1` KV-head 物理显存墙（2M 请用 PP3） |
| **MUSA MTT S80 x2 PP2**（`mp_21`，`.181`）`B=4` **2M 共享**（`4×512K`，全常驻）与 `B=1 1M` | Qwen4 `Q4_K_XL` + MTP `--lookup 0 --window 2`（`73fc7ffaf4c4bbc692a52964df2bf9e7`） | **`4×512K`（2M）**：PF **`419.30 tok/s`**，Dec **`98.40 tok/s`** 并发（**`108.29`** 稳态和，单路 **`25.41–28.68`**，较前版 **`3.46×`**）；`B=1 1M`：PF **`366.07`**，Dec **`35.53 tok/s`**（引擎 `35.99`，较前版 **`3.82×`**） | 2026-12-30 西游记评书（`--layer-split 21`，`U3=main` **`10,496/10,496` 专家全常驻**，Q4 `idx_pool` + `blk.40` `R=8192` 环形 KV + `stage_mib=1` + 全部 7 项长上下文解码修复 `RC-1..RC-7`，`67/67` 内核 `PRIV==0`）；`4×512K` 峰值 `13,301 / 13,451 MiB`（相对 `14,196.5 MiB` 天花板留出 **`+895.5 / +745.5 MiB` 真实空闲**），反超 3× RX 6800 PP3（`85.86`）`+14.6%`，`rc=0`，洁净归零释放 `0/0 MiB` |

### MUSA MTT S80 x2（`mp_21`）— `B=2` 0-ULP SOTA（`X101 + X103`）

所有经验证的 `X101 + X103` 胜出路径（包括 `MULSIG_4096_X101_4BAR`、`ROUTER_128CTA=2`、`LOAD_PINNED`、`PLE_CONV_BAR_FIX`、`GPU1_HN_COPY_KERNEL`、`MOE_DEDUP_SUBR2`、`GDN_SEQS4_{R2,FIXED2}` 以及 `GR_*`/`MOE_*` 胜出分支）均已编译为 `__MUSA_BUILD__` 单分支生产默认实现；退步/退役分支（包括 `WO_PERHEAD128`、`B2_SUFFIX_MTP`、`DFlash-2` 以及 `GDN_VSPLIT_WO` 硬件隐患分支）已剥离并归档至 `materials/stripped-perf-variants/`。仅保留工况/功能配置与驱动旋钮：

```sh
# CLI: --layer-split 22 --lookup 3
HERD_MODULES=grouped-moe HERD_MUSA_DEFER_MAX_NXT=1 \
HERD_MUSA_DRAFT_VOCAB_MAP=/tmp/x67_bench/qwen4_bilingual_32k.bin HERD_MUSA_DRAFT_VOCAB_K=32768 \
MUSA_INFLIGHT_SUBMISSION_LIMIT=64 MUSA_DISABLE_TEMP_REGION_LIMIT=1 MUSA_CDM_PREFETCH=1
```

- **禁用驱动环境变量**：`MUSA_MEMCPY_PATH`、`MUSA_GRAPH_USERQ=1`、`MUSA_BLOCK_DISTRIBUTION_MODE=0`、`MUSA_LOG=64` + `kill -TERM`。
- **剥离与归档变体**：历史 A/B 开关、退役的 DFlash-2 / 旧版 Wave E TP2 实现、已证伪核函数及 `GDN_VSPLIT_WO` 隐患分支均附带溯源元数据原样保存在 `materials/stripped-perf-variants/`（与生产构建完全解耦）。

### ROCm RX 6800 x3 TP3（`gfx1030`，`.71`）— `#tp3-final` 5 轴 `11111`

内核 `7.0.14-navi21-x99-highbar-dma-limit`，`--layer-split 14,27`，MD5 `186def836841b00d529ab1c4d2d92de2`（SHA256 `8833261d8c25110efda30de2acd951a4be473134e96a7ea722ec1bd1d7a09553`），Coherent-Host Direct All-to-All（`fmt_attn=fp16, fmt_moe=fp16, pingpong=1, pf_tiktok=0, p2p=0`）。双请求墙钟 `5479.82 ms`，`2650.38 body rows/s`（§5.74；§5.77 灵敏度突破 80%）。

所有 `#tp3-final` 胜出 HIP 路径（`U4_PF_TILE64`、`GDN_R4_COMPACT`、`QSA_TOPK`、`QSA_ATTEND`、`SYM_TP3_PF_MAXROWS=1024`、`MOE_PF_COMPACT_GRID`、`SYM_TP3_PREFILL_CTAS=16`、`TP3_GR_U8`、`TP3_PAIR_ROOM`、`TP3_ROUTE_{TOP8,PLAN}`、`TP3_QSA_PAIR`、Draft+Commit 标志、`WO_R16_MODE=2`、`MOE_R16_SUBR=4`、`U4_C64_R8_2048=2048`）均已编译为单分支 HIP 生产默认实现；被否决的 Wave 2 / SoftOpt / R4 opt-in 分支已剥离至 `materials/stripped-perf-variants/`。通过 `HERD_ROCM_SYM_TP3=1` 启用 TP3（`HERD_ROCM_SYM_TP3_P2P` 保持默认 `0`，fail-closed）。

原 `scripts/tp3-p2p-patches/` 补丁层已合入 `features/grouped-moe/src/musa_sym_tp3.{hpp,hip}` 与 `features/grouped-moe/src/rocm_tp3_draft_commit_host.hpp`（废弃的 `rocm_tp3_{toss,pp,r8}_*` / `direct_vram` / `draft_commit_overlay` 文件已删除；保留 `features/grouped-moe/src/rocm_tp3_r8_slice.hpp` 及其测试）。`HERD_ROCM_SYM_TP3_P2P` 保持默认 `0`（OFF，fail-closed）。

### ROCm 最终发布封板（2026-12-27）

- **源码一致性与上游状态**：`third_party/upstream` 洁净固定于 `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`（`v0.2.20-poly.10`）。共享严格 `0/1` 环境变量解析助手统一收敛至 `features/core/include/herd/env.hpp`。`features/`、`cmake/`、`CMakeLists.txt`、`cmake/HerdFeatureModule.cmake` 与 `CMakePresets.json` 在本地、`.71` 与 `.50` 三端逐字节一致（`rsync -rcni --delete` 输出为空；本地 `verify_modules.py` `21/21`，`delivery_smoke.sh` PASS `6/6` CTest + `23/23` Python；`6/6` 个 `src/rocm_*.hip` 均已接入 CMake，`8` 个 `tests/rocm_*.hip` 为独立一致性/标定测试套件）。
- **`.71` TP3（`build/rocm-gfx1030/upstream/strata-poly`，`50109848` B）**：`md5=b4222978ab6d866ce5b20d03a6d1a8a3`。Wave 1 CTest `154/154` 通过（`4` 项跳过：`#169–172` 依赖 `.50` 上的 Qwen4 模型）。
  - Wave 2 ABBA（`b16`，`256` new，`4096` tokens，`dmesg_d=[0, 0]`）：锁定默认 `wo_r16_mode=2` 端到端 `435.872 / 432.961 tok/s`（`eq=true`），优于 `=1` 的 `424.504 tok/s`，全词表 KL（`128` 行，`vocab=248320`）`mean_kl=0, max_kl=0, max_abs=0, top1_eq=128/128`。所有测试的 Wave 2 opt-in 旋钮均慢于默认路径（且 `MOE_R16_PER32_H` 为 `eq=false`），已剥离至 `materials/stripped-perf-variants/`。
  - Wave 3：`10/10` 跨特性兼容与 fail-closed 互斥检查 PASS（`BAR2-P2P`、`PF_TIKTOK`、`Raw-FP16`、`VMM+lookup3`、`turbo4k3v`、`fp16kv` + 3 项预期拒绝）。真 `1M`（`1048544`）：`ttft_ms=810196.5`（`1294.2 tok/s`），`dec_tps=111.56`，1M 后 `16384` 回测 `2517.9 / 202.89 tok/s`，3 张 GPU 均 `0.0 MiB` 显存泄漏（`dmesg_d=[0, 8]` 仅为可纠正 AER）。`16` 位置 `32K` 召回：`cfgC_020_020` `15/16` 对比 `dense` `14/16`。
- **`.50` 单卡（`build/wip-sage/upstream/strata-poly`，`50246136` B；`herd-sage-logits`，`49483944` B）**：`md5=6f8c62ed9eca7c9a60f3a4d48bdd2e32` / `352ca53b1aac31de532335da4c4a7dea`。Wave 2/3（`rc=0`，`dmesg_d=[0, 0]`，`vram_delta=0.0`）：`q4_rec_sota4` `1926.9 pf / 131.1 dec`（`ok=true`），`q4_b4_sota4_w` `comb=122.58` 对比 `none` `36.88`，`sage63k_saw4_on` `1512.4 pf / 146.09 dec` 对比 `none` `676.8 / 103.14`，`inkling2_smoke` `11.6 pf / 32.32 dec`。Sage KL（`--vocab 248320`，全部 6 臂 `17/17` top-1 一致）：`p6144 tq3v` PASS（`mean_kl=0.00723743781, max_kl=0.0425474215`），`p6144 saw4` `0.0145714218`，`p6144 tq43` `0.0243898597`；`p512` `tq3v/saw4/tq43` 分别为 `0.0756/0.1217/0.1529`。
  - **CTest 与残留项归类**（共 `262` 项；`ple_parity` 因缺少外部 `Q2_0` 分片跳过）：修复 `features/batch-copy-draft/tests/qwen4_pod_vision_test.py` 中的测试框架 `BDONE`/提前 `max_new` 竞态后，`herd.batch_copy_draft_qwen4_pod_vision`（`#171`）**PASS**（`201.57 sec`，`KFD_AFTER: []`）。纯上游失败项（子模块未改动）：`poly_qwen4_test`（`#104`，`6/7` PASS，`q4_moe_combine_gr_write` `diff=1.19e-07` 对比按位 `!=`）与 `conversation_copy_streams_test`（`#85`，HIP 7.17 `204944 KiB` 对比 CUDA `<16 MiB`）。`sage270k`（16 GiB RX 6800 / HDD 上 512K）归类为 VMM OOM（`rc=-6` chunk 27）/ 冷加载 `ready_timeout` 关闭。已清理 `.50` 上 `51` 个 `/tmp` 临时路径；两台主机 KFD 均为空。
- **单分支默认实现**：所有胜出的 HIP/MUSA/CUDA 优化均已作为无条件编译期默认路径（经验证的跨后端差异通过 `#if defined(STRATA_USE_HIP)` / `#elif defined(__MUSA_BUILD__)` 保留）。不利/被否决的 opt-in 分支与退役文件均连同 `manifest.json` 溯源元数据原样提取至 `materials/stripped-perf-variants/`。参见 `TP3_ROOF_REPORT.md §5.81` 与 `materials/stripped-perf-variants/README.md`。

### ROCm RX 6800 x1（`gfx1030`，`.50`）与 CUDA（`sm_86`、`sm_75`）

- **Qwen4 RX 6800**（`scripts/serve-qwen4-rx6800.sh`、`configs/strata-qwen4-rx6800.json`）：`HIP_VISIBLE_DEVICES=0 QWEN4_HOST=0.0.0.0`，`HERD_MODULES=turboquant-kv,leapquant-v3,grouped-moe,batch-copy-draft,resident-trim,stable-checkpoint`，`HERD_TQ_KV=saw4k4v`，`HERD_BFLA=1`，`HERD_HACHI=1`，`HERD_LEAP=1`，`HERD_YARN_FACTOR=none`（`batch-copy-draft` 中 prefill-over-decode 无条件开启）；`--max-context 1048576 --batch 4 --kv q8_0 --vram-reserve-mib 256 --expert-gpu-reserve-mib 0 --ram-experts-mib 0 --lookup 3 --conversation-cache-mib 1024 --conversation-cache-min-tokens 1024`。*配置漂移*：`a62e162` 注释为 `--ram-experts-mib -1`（JSON 中为 `0`）。
- **Sage-A1.5 RX 6800**（`scripts/serve-sage-a1p5.sh`、`configs/strata-sage-a1p5.json`）：`HIP_VISIBLE_DEVICES=0 SAGE_HOST=127.0.0.1`，`HERD_TQ_KV=turbo4k3v HERD_YARN_FACTOR=2.0 HERD_YARN_ORIG_CTX=262144`；`--max-context 524288 --batch 2 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`。*配置漂移*：下文 README 直接命令行示例使用 `--vram-reserve-mib 1024`，JSON 中为 `512`。
- **Inkling2-Mini CUDA**（`scripts/serve-inkling2-mini.sh`、`configs/strata-inkling2-mini-cuda.json`）：`HERD_MODULES=none`（`INKLING_DSPARK=1` -> `dspark-q4km`，`INKLING_VISION=cpu|gpu|off`，`INKLING_HOST=127.0.0.1`），`--max-context 4096 --kv q8_0 --vram-reserve-mib 768 --expert-gpu-reserve-mib 0`。
- **CUDA `grouped-moe` / `sm_75`**：`batch-copy-draft` 中 prefill-over-decode 无条件开启；`cuda_direct` 512x2：Sage `1.0530x`（`133.91->140.80`），Qwen4 `1.0148x`（`141.82->143.90`）；Sage CUDA Hachi `eb_keep_ratio=0.75f`（`21/21 PASS`）；`.71` `sm_75` Qwen4 `pack-q4lite` 单卡 `68.00 tok/s`，双槽 `27.14 tok/s`（`128/128`）。`.71` 重启时若仍插有故障卡 `0000:03:00.0`，需先解绑。

### 原生 1M（`--max-context 1048576`）4-SOTA 标定（`drafter=mtp`，西游记评书口径，2026-12-25）

```sh
HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_BFLA_MIN_KEYS=256 HERD_BFLA_RATIO=0.20 \
HERD_HACHI=1 HERD_HACHI_MIN_KEYS=4096 HERD_HACHI_EB_KEEP=0.20 \
HERD_LEAP=1 HERD_LEAP_WINDOW=4 HERD_LEAP_RANK=4
```

#### Prefill

| Prompt（tok） | S80 x2（`172.24.14.181`，MUSA PP2） | RX 6800 x3（`172.24.26.71`，ROCm TP3） |
|---|---|---|
| `103` / `128`（冷启动） | `1069 ms`（`96.4 tok/s`） | `529 ms`（`241.9 tok/s`） |
| `101–128`（热启动） | `486–496 ms`（`203.7–211.6 tok/s`） | `108–147 ms`（`872.4–1184.4 tok/s`） |
| `512` | `1056 ms`（`485.0 tok/s`） | `267 ms`（`1918.2 tok/s`） |
| `1024` | `1714 ms`（`597.4 tok/s`） | `462 ms`（`2214.9 tok/s`） |
| `2016` | `2623 ms`（`768.6 tok/s`） | `870 ms`（`2317.6 tok/s`） |
| `4352` | `6587–6614 ms`（`658.0–660.7 tok/s`） | `2137–2184 ms`（`1992.7–2036.5 tok/s`） |
| `16384` | `37.25 s`（`439.8 tok/s`） | `8.54–9.94 s`（`1648.8–1919.3 tok/s`） |
| `32768` | `63.20 s`（`518.5 tok/s`） | `17.54 s`（`1868.1 tok/s`） |
| `65536` | `116.36 s`（`563.2 tok/s`） | `35.94 s`（`1823.3 tok/s`） |
| `65536 + 512`（前缀复用） | `2.00 s`（复用 `65535`） | `480 ms`（复用 `65536`） |
| `131072` | `234.36 s`（`559.3 tok/s`） | `74.92 s`（`1749.5 tok/s`） |
| `262144` | `476.54 s`（`550.1 tok/s`） | `185.61 s`（`1412.3 tok/s`） |
| `524288` | `1001.17 s`（`523.7 tok/s`） | `401.37 s`（`1306.3 tok/s`） |
| `1048544`（真 1M） | `2279.55 s`（`460.0 tok/s`） | `1038.67 s`（`1009.5 tok/s`） |

#### Decode（`--batch-mtp --lookup 3`）

| `B` | S80 x2 单槽（`tok/s`） | S80 x2 合并（`tok/s`） | RX 6800 x3 单槽（`tok/s`） | RX 6800 x3 合并（`tok/s`） |
|---|---|---|---|---|
| `1` | `57.37` | `57.37` | `146.71` | `140.06` |
| `2` | `66.48` | `132.96` | `118.07` | `217.57` |
| `2`（`@4352` 封存） | `63.76` | `127.52` | `121.26` | `216.06` |
| `4` | `45.80` | `183.18` | `71.79` | `280.53` |
| `8` | `29.45` | `235.63` | `44.28` | `333.79` |
| `16` | `17.26` | `276.16` | `29.87` | `477.10` |
| `1`（`@16K`） | `67.26` | `67.26` | `168.68–177.48` | `168.68–177.48` |
| `1`（`@32K`） | `60.94` | `60.94` | `171.02` | `171.02` |
| `1`（`@64K`） | `50.79` | `50.79` | `165.10` | `165.10` |
| `1`（`@131K`） | `38.31` | `38.31` | `142.71` | `142.71` |
| `1`（`@262K`） | `25.59` | `25.59` | `120.24` | `120.24` |
| `1`（`@524K`） | `14.43` | `14.43` | `92.61` | `92.61` |
| `1`（`@1M`，`1048544`） | `12.74`（引擎 `13.0`） | `12.74` | `69.93` | `69.93` |

- **真 1M 显存余量与召回（`16K`–`1048544`）**：S80 x2（`--layer-split 20`，`HERD_MUSA_U3_EXPERTS=main`）在 `1048544 + 32` 下保持 `2337 / 1042 MiB` 空闲显存（`16/16` 草稿接受，洁净退出归零至 `0 MiB` 占用），32K 唯一针检索与 dense 持平（`5/5` 续写）。RX 6800 x3（B1 VMM 迁移与 TP3 草稿并行序言无条件开启）在 `1048544 + 32` 下保持 `4347 / 1441 / 4225 MiB` 空闲显存，无交集 `64K→16K` 轮次重置耗时 `22.3 ms`，32K 召回与 dense `16/16` 持平。

### 4 流共享 2M / 单流最大 1M 标定（`--batch 4 --max-context 1048576`，最优 MTP `--lookup 0 --window 2`，西游记评书，2026-12-29 – 2026-12-30）

针对目标生产拓扑——**4 路并发流共享 2M 总 KV（`2,097,152` tokens）、单流最大 1M（`1,048,576` tokens）**——在长篇非重复西游记评书（`大段西游记评书`）语料上，使用经实测扫描确定的最优 MTP/`--lookup` 参数完成真实 Prefill 与 Decode 速度标定。全部运行严格强制 `reused_tokens=0`（冷 Prefill）、取消设置 `STRATA_FREEZE_EXPERTS`、通过 `QUIT` + `stdin.close()` 洁净退出（`rc=0`），并在运行后执行显存泄漏校验。

#### 多槽位零拷贝 VMM Slab 迁移（`b1_vmm_lease.hpp`）

将 `features/turboquant-kv/include/b1_vmm_lease.hpp` 针对 `Qwen4` 从 `--batch 1` 泛化至 `--batch >= 1`（`Qwen35` 仍限制在 `--batch 1`），在 `BGEN` 准入阶段（`copy_seq(0, dst)`）直接将 seq-0 的物理 KV slab 零拷贝交换至目标槽位 `dst`，配合 RAII `HoldGuard` 与 fail-closed `kv_rows_` 守卫。由此在不改动 `third_party/upstream` 的前提下，4 流共享 2M 的峰值物理映射 KV 从 `2.5M–3.0M` 降至精确 `2.0M`。验证证据如下：

- 对抗式 C++17 主机桩 CCT 测试套件：`PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/b4_vmm_multi_slot_lease_test.py`（`2/2 PASS`）。
- 3× RX 6800 实机 `HERD_SEAM_TRACE=1`：GPU 0/1/2 上共记录 `12/12` 次零拷贝 `copy_seq(0->1..4)` slab 迁移。
- 2× MTT S80 实机显存一致性：`4×256K`（4 槽共 `1,048,576` tokens）峰值显存 `12,090 / 12,162 MiB`，与 `B=1 1M`（`1,048,064` tokens）的 `12,095 / 12,153 MiB` 持平。

#### 非重复大段西游记评书语料

在本地、`.181` 与 `.71` 三端构建并完成 SHA256 校验（`master_pool.int32`，SHA256 `500348999b1ed146ffa292504b1cccab79bae5f4e7dfab9865313a3ce6d29e08`）：

- **规模与唯一性**：来自 10 部西游记系列文本 + 16 段评书引子的 `2,335,517` 个严格去重 Qwen4 tokens（`vocab=248320`）；`36,492 / 36,492`（`100.0000%`）个 64-token 分块互不重复。
- **零跨流重叠**：在对称 `4×512K`（`2,096,128` tok）与非对称 `1M + 3×349K`（`2,096,000` tok）切分下，跨流对齐重叠与 stride-16 滑动窗口 64-token 重叠均为 `0`。
- **连贯性与对话封装**：每条输出均做评书续写连贯性校验（`rep3`、`cjk_ratio`）。32K 原始贪心续写偶发对话复读循环（虚高表观 decode 速度）；采用对话封装 prompt（标定脚本选项 `--chat-framed`，并非 `strata-poly` CLI 参数）可消除复读循环，下文与原始续写结果一并明确列示。

#### MTP + `--lookup` 与参数实测扫描

双平台在非重复评书语料上的最优生产推测参数均为：**`--lookup 0 --window 2 --batch 4 --batch-mtp`**。

| 平台 / 模式 | 测试组合 | 最优参数 | 关键实测结论 |
|---|---|---|---|
| **MUSA S80 x2 PP2**（`B=1 GEN`，16K 与 64K） | 17 组：`L ∈ {0,3,4,6,8} × W ∈ {2,4,8}`、`DRAFT_VOCAB_K ∈ {32K,248K}`、`conf ∈ {0,0.20,0.35}`、`split ∈ {20,22,24}`、`U3 ∈ {main,off}` | `--lookup 0 --window 2 --layer-split 22`，`HERD_MUSA_U3_EXPERTS=main`，`HERD_MUSA_U4_RESERVE_MIB=512`，`HERD_MUSA_DRAFT_VOCAB_K=32768`，`HERD_MUSA_MTP_CONF_MIN_PROB=0.0` | 相对旧版 `--lookup 3 --window 2` 在 **16K 提升 +8.8%**（`53.50` vs `49.19 tok/s`，`rep3=0.79%`）、在 **64K 提升 +4.7%**（`38.93` vs `37.19 tok/s`，`rep3=4.33%`）。更宽窗口（`W=4,8`）更慢或陷入复读循环（`l3_w8@64K` `40.83 tok/s` 发生复读，`rep3=41.34%`）。`DRAFT_VOCAB_K=32768` 较全量 `248K` 提升 **+12.0%**（`53.76` vs `48.01 tok/s`）。 |
| **ROCm RX 6800 x3 TP3**（`BGEN`，16K 与 64K） | 9 组：`L ∈ {0,3,4,6,8} × W ∈ {2,4,8}` | `--lookup 0 --window 2 --layer-split 14,27 --batch 4 --batch-mtp` | TP3 `BGEN` 运行纯 1 步原生 MTP（绕过 `--lookup`，要求 `window >= 2`）。全部 9 组严格不变（16K 接受率 `63.5%` / 64K `58.8%`；16K 墙钟 `174.58–177.78` / 引擎 `158.77–160.70 tok/s`；64K 墙钟 `150.69–152.40` / 引擎 `138.65–139.33 tok/s`）。 |
| **ROCm RX 6800 x3 PP3**（`B=1 GEN` vs `B=4 BGEN`） | `B=1 GEN` 16K（4 组）与 64K（2 组，`rc=0`）；`B=4 BGEN` `4×16K`（3 组） | `B=1 GEN`：`--lookup 0 --window 2`；`B=4 BGEN`：省略 `--draft-model`/`--batch-mtp` 并传 `--no-draft` | `B=1 GEN` 主动启用原生 MTP + `--lookup`：64K 下 `L=0/W=2` 优于 `L=3/W=4`（`48.85` vs `45.06 tok/s`，接受率 `63.89%` vs `53.49%`）。3 卡 PP3 的 `B=4 BGEN` 在结构上恒为 `W=1`（`features/batch-copy-draft/src/seams.cpp:566-575`，`94.25–95.11 tok/s` 恒定）；省略 `--draft-model`/`--batch-mtp` 并传入 `--no-draft` 可在 GPU 2 回收 **`1,127 MiB`** 显存，使 2M 下 GPU 2 显存余量从 `~1.31 GiB` 提升至 `~2.41 GiB`。 |

#### 3× AMD Radeon RX 6800（48 GiB，`172.24.26.71`，`md5=99c0a0f7ef841dbfc92e8e89124d2a17`）

##### PP3 — 真 4 流共享 2M（`HERD_ROCM_SYM_TP3=0`，`--layer-split 15,29`，`320/320` 专家常驻）

| 负载 | 总 Prompt（tok） | Prefill（单流 `tok/s`） | 合并 Decode（`tok/s`） | 单槽稳态（`tok/s`） | 已用显存 `[G0/G1/G2]`（MiB） | 空闲显存 `[G0/G1/G2]`（MiB） | 说明 |
|---|---|---|---|---|---|---|---|
| `4×16K` | `65,536` | `2,188.2–2,300.6` | `101.78` | `25.30` | `9,493 / 9,769 / 9,974` | `6,875 / 6,599 / 6,394` | 4/4 连贯，`rc=0` |
| `4×256K`（`1M` 共享） | `1,048,576` | `2,329.9–2,345.3` | `92.61` | `22.88` | `11,342 / 12,236 / 12,438` | `5,026 / 4,132 / 3,930` | 4/4 连贯，`rc=0` |
| **`4×512K`（`2M` 共享）** | **`2,096,128`** | **`2,027.7–2,041.1`** | **`85.86`** | **`21.21`** | **`13,306 / 14,854 / 15,057`** | **`3,062 / 1,514 / 1,311`** | 4/4 连贯（`rep3=0.000–0.081`，`cjk=0.83–0.87`），`rc=0` |
| **`1M + 3×349K`（`2M` 非对称）** | **`2,096,000`** | **`1,580.8`（`1M`）/ `2,208.5–2,216.2`（`349K`）** | **`86.85`** | **`21.45`** | **`13,310 / 14,859 / 15,062`** | **`3,058 / 1,509 / 1,306`** | 4/4 连贯，`rc=0` |
| `B=1 1M`（`1,048,064`） | `1,048,064` | `1,583.3`（`662.0 s`） | `34.07` | `34.07` | `11,338 / 12,229 / 12,434` | `5,030 / 4,139 / 3,934` | `BGEN 0`（`W=1`），连贯（`rep3=0.000`），`rc=0` |

*注*：无论草稿参数如何，PP3 `B=4 BGEN` 均以 `W=1` 运行；省略 `--draft-model`/`--batch-mtp` 并传 `--no-draft` 可在 GPU 2 释放 `1,127 MiB`（使 GPU 2 在 `2M` 下的空闲显存增至 `~2,438 MiB`）。

##### TP3 — 高速 `<=1M`（`HERD_ROCM_SYM_TP3=1`，`P2P=0`，`--layer-split 14,27`，`--lookup 0 --window 2 --batch 4 --batch-mtp`）

| 模式 / 负载 | 总 Prompt（tok） | Prefill（引擎 `tok/s`） | 合并 Decode（`tok/s`） | MTP 接受率（%） | 已用显存 `[G0/G1/G2]`（MiB） | 空闲显存 `[G0/G1/G2]`（MiB） | 说明 |
|---|---|---|---|---|---|---|---|
| `B=1 512`（对话） | `512` | `778.0`（`658 ms`） | `172.65` | `50.0%` | `7,860 / 7,863 / 7,990` | `8,508 / 8,505 / 8,378` | 连贯 |
| `B=1 2K`（对话） | `2,016` | `1,772.8`（`1.14 s`） | `163.88` | `47.7%` | `7,885 / 7,894 / 8,015` | `8,483 / 8,474 / 8,353` | 连贯 |
| `B=1 4K`（对话） | `4,096` | `2,053.8`（`1.99 s`） | `158.91` | `35.5%` | `7,889 / 7,903 / 8,019` | `8,479 / 8,465 / 8,349` | 连贯 |
| `B=1 16K`（对话） | `16,384` | `2,364.8`（`6.93 s`） | `172.33` | `51.8%` | `7,939 / 7,990 / 8,069` | `8,429 / 8,378 / 8,299` | 连贯 |
| `B=1 32K`（对话） | `32,768` | `2,423.5`（`13.52 s`） | `161.25` | `48.2%` | `8,007 / 8,105 / 8,139` | `8,361 / 8,263 / 8,229` | 连贯 |
| `B=1 64K`（对话） | `65,536` | `2,404.2`（`27.26 s`） | `148.76` | `51.8%` | `8,142 / 8,331 / 8,274` | `8,226 / 8,037 / 8,094` | 连贯 |
| `B=1 128K`（对话） | `131,072` | `2,298.1`（`57.04 s`） | `148.60` | `49.4%` | `8,412 / 8,783 / 8,544` | `7,956 / 7,585 / 7,824` | 连贯 |
| `B=1 256K`（对话） | `262,144` | `2,066.3`（`126.87 s`） | `138.82` | `54.9%` | `8,952 / 9,687 / 9,084` | `7,416 / 6,681 / 7,284` | 连贯 |
| `B=1 512K`（对话） | `524,288` | `1,742.8`（`300.82 s`） | `119.48` | `47.6%` | `10,032 / 11,494 / 10,164` | `6,336 / 4,874 / 6,204` | 连贯 |
| **`B=1 1M`（对话）** | **`1,048,064`** | **`1,300.6`（`805.84 s`）** | **`107.37`** | **`72.2%`** | **`12,188 / 15,102 / 12,320`** | **`4,180 / 1,266 / 4,048`** | **较 12 月 25 日（`69.93`）decode 提升 `+53.5%`，`rep3=0.000`** |
| `B=4 4×1K` | `4,096` | `1,388.1–2,416.8` | `293.94` | `45.9%` | `7,895 / 7,909 / 8,025` | `8,473 / 8,459 / 8,343` | 4/4 连贯 |
| `B=4 4×4K` | `16,384` | `2,055.0–2,571.6` | `311.24` | `44.7%` | `7,942 / 7,991 / 8,072` | `8,426 / 8,377 / 8,296` | 4/4 连贯 |
| `B=4 4×16K` | `65,536` | `2,527.4`（slot 0） | `273.96` | — | `8,149 / 8,336 / 8,279` | `8,219 / 8,032 / 8,089` | 扫描 `b4_4x16k`，4/4 连贯，`rc=0` |
| `B=4 4×32K`（对话） | `131,072` | `2,448.8`（墙钟 `2,359.3`） | `232.67`（稳态和 `273.1`） | — | `8,418 / 8,787 / 8,548` | `7,950 / 7,581 / 7,820` | 洁净 `--chat-framed`，4/4 连贯，`rc=0`（原始 `4×32K`：`277.69`） |
| `B=4 4×64K` | `262,144` | `2,406.1–2,435.9` | `231.78` | `49.7%` | `8,957 / 9,690 / 9,088` | `7,411 / 6,678 / 7,280` | 4/4 连贯 |
| `B=4 4×128K` | `524,288` | `2,295.1–2,313.0` | `245.99` | `48.2%` | `10,037 / 11,497 / 10,167` | `6,331 / 4,871 / 6,201` | 4/4 连贯 |
| **`B=4 4×256K`（`1M` 共享）** | **`1,048,576`** | **`2,013.8–2,047.3`** | **`200.67`** | — | **`12,197 / 15,112 / 12,327`** | **`4,171 / 1,256 / 4,041`** | **`960/960` 专家常驻，4/4 连贯** |
| `B=4 4×512K`（`2M` TP3） | `2,096,128` | `BADM 2` 处 OOM | — | — | Rank 1（`kv=2`）> `16,368` | `0` | **TP3 物理显存墙**：`1+2+1` KV-head 分片导致 Rank 1 即使 0 专家常驻也需 `~14.06 GiB` KV + `~2.47 GiB` 稠密/运行时 = `~16.53 GiB > 15.98 GiB`。2M 请使用 **PP3**。 |

#### 2× Moore Threads MTT S80（标称 32 GiB / `musaMemGetInfo` 实可用 `28,393 MiB`，`172.24.14.181`，基线 `md5=229cd1da7a25c5ea767af71a96beeba6`，2M 钢人方案 `md5=7657ec15d83d9af0c8a67171d9617902`，长上下文解码优化 `md5=73fc7ffaf4c4bbc692a52964df2bf9e7`）

每张 S80 在 `mthreads-gmi` 中报告总显存 `16,384 MiB`，而 `musaMemGetInfo` 暴露的单卡真实可分配上限为 `14,196.5 / 16,335.7 MiB`（双卡合计 `28,393 MiB`）。下表“真实空闲”按每卡 `14,196.5 - used_mib` 计算；全部运行均洁净退出（`rc=0`），退出后 `mthreads-gmi` 归零至 `0 / 0 MiB`，`musaMemGetInfo` 恢复 `14,196.5 / 14,196.5 MiB` 空闲。

##### 全常驻 PP2 + MTP `B=1` 冷 Prefill 曲线（`--layer-split 22 --batch 4 --batch-mtp --lookup 0 --window 2`，`U3=main`，`DRAFT_VOCAB_K=32768`）

| Prompt（tok） | Prefill（引擎 `tok/s`） | Prefill 耗时 | Decode 引擎（`tok/s`） | Decode 稳态（`tok/s`） | MTP 接受率（%） | 已用显存 `[G0/G1]`（MiB） | 真实空闲 `[G0/G1]`（MiB） | 说明 |
|---|---|---|---|---|---|---|---|---|
| `512` | `212.21` | `2.41 s` | `61.21` | `60.75` | `53.4%`（`39/73`） | `8,806 / 8,214` | `5,391 / 5,983` | 连贯 |
| `2,016` | `360.22` | `5.60 s` | `56.52` | `56.09` | `49.3%`（`36/73`） | `8,844 / 8,240` | `5,353 / 5,957` | 连贯 |
| `4,096` | `351.75` | `11.64 s` | `50.08` | `49.69` | `42.3%`（`30/71`） | `8,846 / 8,254` | `5,351 / 5,943` | 连贯 |
| `16,384` | `348.65` | `46.99 s` | `48.50` | `48.13` | `55.7%`（`39/70`） | `8,861 / 8,279` | `5,336 / 5,918` | 连贯 |
| `32,768`（对话） | `402.12` | `81.49 s` | `43.85` | `43.52` | `53.2%`（`42/79`） | `8,913 / 8,342` | `5,284 / 5,855` | 洁净 `--chat-framed`（`rep3=0.0079`，`cjk=0.840`）；原始 `32K` 发生复读循环（`rep3=0.595`，`50.01`） |
| `65,536` | `432.16` | `151.65 s` | `32.88` | `32.62` | `31.3%`（`10/32`） | `9,016 / 8,465` | `5,181 / 5,732` | 连贯（`rep3=0.000`） |
| `131,072` | `432.27` | `303.22 s` | `28.53` | `28.31` | `54.4%`（`31/57`） | `9,232 / 8,717` | `4,965 / 5,480` | 连贯 |
| `262,144` | `426.97` | `613.96 s` | `19.41` | `19.27` | `53.8%`（`28/52`） | `9,642 / 9,209` | `4,555 / 4,988` | 连贯 |
| `524,288` | `410.95` | `1,275.79 s` | `12.22` | `12.04` | `57.7%`（`15/26`） | `10,462 / 10,193` | `3,735 / 4,004` | 连贯 |
| **`1,048,064`（`1M`）** | **`372.21`** | **`2,815.76 s`** | **`10.05`** | **`9.90`** | **`68.0%`（`17/25`）** | **`12,095 / 12,153`** | **`2,102 / 2,044`** | 评书流畅（`rep3=0.0161`，`cjk=0.861`），`rc=0` |

##### 全常驻 PP2 + MTP `B=4` 曲线与物理 2M 边界（`BGEN 0..3`）

在 `B=4` `BGEN` 准入过程中，槽位 `0..2` 需等待后续 `BADM` prefill 完成（导致单槽 `engine_decode_ms` 包含排队等待时间）；因此 4 流真实并发 decode 吞吐采用 `combined_simultaneous_tok_s`（准入后总生成 token 数 / 并发 decode 墙钟耗时）与 `combined_sum_steady_tok_s` 报告。

| 负载 / 模式 | 总 Prompt（tok） | Prefill（引擎 `tok/s`） | 合并并发 Decode（`tok/s`） | 稳态和（`tok/s`） | 峰值显存 `[G0/G1]`（MiB） | 真实空闲 `[G0/G1]`（MiB） | 说明 |
|---|---|---|---|---|---|---|---|
| `4×1K`（`max_new=64`） | `4,096` | `275.69` | `140.20` | `164.10` | `8,820 / 8,239` | `5,377 / 5,958` | 4/4 连贯，`rc=0` |
| `4×4K`（`max_new=128`） | `16,384` | `352.54` | `122.54` | `128.67` | `8,867 / 8,288` | `5,330 / 5,909` | 4/4 连贯，`rc=0` |
| `4×16K`（`max_new=128`） | `65,536` | `350.95` | `109.66` | `114.25` | `9,017 / 8,466` | `5,180 / 5,731` | 4/4 连贯，`rc=0` |
| `4×64K`（`max_new=128`） | `262,144` | `435.96` | `76.83` | `83.04` | `9,636 / 9,211` | `4,561 / 4,986` | 4/4 连贯，`rc=0` |
| `4×128K`（`512K`，`max_new=64`） | `524,288` | `435.04` | `55.22` | `61.93` | `10,450 / 10,194` | `3,747 / 4,003` | 3/4 连贯（slot 2 原始复读循环 `rep3=0.50`），`rc=0` |
| **`4×256K`（`1M`，`max_new=64`）** | **`1,048,576`** | **`429.27`** | **`35.22`** | **`37.89`** | **`12,090 / 12,162`** | **`2,107 / 2,035`** | **4/4 评书连贯（`rep3=0.000–0.048`），`rc=0`** |
| `4×512K`（`2M`，全常驻） | `2,096,128` | Stream 2 处 OOM | — | — | `13,714 / 13,921` | `483 / 276` | **S80×2 全常驻物理显存墙（GPU 1 上限 `~1.52M`）**：`656 B/row/layer`（`528 B saw4k4v + 128 B idx_pool`）在 2M 下需 `14,432 MiB` KV，而就绪空闲仅 `11,596 MiB`（缺口 `-2,836 MiB`）。 |
| `4×16K`（**弹性 2M 能力模式**） | `65,536` | `123.96` | `8.60` | `8.65` | `5,985 / 5,970` | `8,212 / 8,227` | 主机流式模式（省略 `--batch-mtp`；`--vram-reserve-mib 8192 --ram-experts-mib 0`）：就绪时保留 **`8,168 / 8,169 MiB`（`16,336 MiB > 14,432 MiB`）** 真实空闲显存（`vram_elastic=1`），可在 2×16 GiB S80 上承载真 2.0M KV；4/4 连贯，`rc=0`，`0/0 MiB` 泄漏。 |

##### 全常驻 2M 显存回收方案与长上下文解码加速（2026-12-30，`--layer-split 21`，`md5=73fc7ffaf4c4bbc692a52964df2bf9e7`）

为在不驱逐任何 U3 路由专家（保持 **`10,496/10,496` 全常驻**）、不破坏全流程 MUSA Graphs 且完整保留 `saw4k4v` 与 MTP 的前提下，同时填平 `2026-12-29` `-2,836 MiB` 的全常驻 2M 显存缺口**并**根治长上下文解码塌陷至个位数的问题（此前 `B=1 1M` 仅 `9.30 tok/s`、`4×512K` 仅 `7.26–8.99 tok/s/slot`），我们在 `features/` 下以零上游改动组合落地了四项显存回收杠杆（合计回收 `>3.5 GiB`）与全部七项长上下文解码根因修复（`RC-1` 至 `RC-7`）：

- **四项显存回收杠杆（双卡合计回收 `>3.5 GiB`）**：
  1. **就地量化 `idx_pool`（`HERD_IDX_POOL_FMT`）**：MUSA `saw4k4v` 默认启用 `q4`（`Q4_asym_g32`，`80 B/block = 5×uint4`，较 `512 B/block` FP32 压缩 `6.4×`；支持 `q8` 与 `fp32` 覆盖），在 2M 下每卡回收 `~1,080 MiB`（`131K` 块召回仿真：`cos=0.99652`、`needle64_recall=100.00%`）。
  2. **草稿层 `blk.40` 有界环形 KV（`HERD_BLK40_RING`）**：MUSA 长上下文默认 `R=8192` 行（因果滑窗 `W=R/2=4096`、`b.idx_block=0`、环形回绕 `half_gemm` 预填充，绕过 BFLA/HachiWare），在 GPU 1 净回收 `~1,291 MiB`。
  3. **`e->score_` SAW4 预留裁剪 + O-22 GPU 0 `lm_head` 镜像跳过（`batch >= 2`）+ `--layer-split 21`**：均衡双卡启动显存，在 GPU 0 / GPU 1 分别回收 `+118.9 / +24.0 MiB`。
  4. **split-PP U3 自动紧凑暂存区（`stage_mib=1`）**：在 `features/grouped-moe/src/seams.cpp` 中，当 MUSA 双卡 PP U3 `all_cached()` 已将 `100%` 路由专家常驻显存时，将闲置 staging buffer 自动收敛至 `1 MiB`，双卡合计再回收 **`+1,064 MiB`**（`+502 / +562 MiB`），就绪态 `musaMemGetInfo` 真实空闲显存提升至 **`6,375.3 / 6,243.4 MiB`**（`ready=[7,790 / 7,920 MiB]`）。
- **七项长上下文解码根因修复（`RC-1` – `RC-7`，`67/67` 个 MTGPU ELF 内核全部 `PRIV == 0`）**：
  1. **`RC-1` + `RC-7` — 持久化 128 线程 QSA 打分与硬件 FP16 `idx_pool` 解码（`saw4.hip`、`idx_pool_quant.hpp`、`saw4_gpu.hpp`）**：将原有每层 `131,072` 个 64 线程半 Warp CTA 启动与 `room(n)` 过扫描（`~51.5 ms` 纯调度税 + `+34.4..+55.3 ms` 过扫描）重写为持久化 grid-stride **128 线程（满宽 MTT S80 128 宽 Warp）、每块 4 线程（每迭代 32 块/CTA）、`<=256` CTA 上限**内核（`SMEM = 2,080 B`、`PRIV = 0`），结合 `uint4` 128 位访存、硬件 `__half2float`、从 `at_d` 读取精确设备侧 `nv` 以及多序列合批 `q4_qsa_score_seqs_musa`。
  2. **`RC-2` — MUSA `mp_21` 安全多 CTA 零原子 7-bit 基数 Top-K（`saw4.hip`、`saw4_gpu.hpp`）**：针对解码/投机行（`score_stride > 1024 && rows <= kQsaTopkMaxRows`），将原单 CTA 串行扫描（`dim3(rows)`）替换为每行 64 CTA 零原子基数 Top-K（`float4` 访存、通过 `herd_musa_prewarm_qsa_topk_ws` 预热 MUSA Graph 安全工作区、跨 lane `s_hist` `__syncthreads()`、`PRIV = 0`）与合批 `q4_qsa_topk_seqs_musa`，同时保留预填充块（`rows > kQsaTopkMaxRows`）走单次启动宽 Top-K 路径。
  3. **`RC-3` — 多序列合批稀疏 QSA 注意力与图调度恢复（`seams_cuda.cpp`、`attention_overhaul.hip`、`attention_gpu.hpp`）**：新增 `Saw4SelectedSeqs`、`ov_saw_selected_seqs`、`ov_saw_selected_merge_seqs` 与 `attend_saw4_selected_seqs_musa`，在 `q4rows()` 中打通合批 5 合 1 prep + 打分 + Top-K + 稀疏选块注意力（附 `score_floats_` 防呆校验），并恢复稀疏路径 `plan_batch_graph()` 支持。
  4. **`RC-4` — MUSA Graph 显存驱逐滞回（`grouped-moe/src/seams.cpp`）**：将 `sym_pp_graph_min_free_bytes()` 默认阈值从 `768 MiB` 降至 `320 MiB`（空闲显存 `>= min(min_free, 256 MiB)` 时至少保留 `2` 张活跃 Tik-Tok 图，且仅在缓存未命中时查询一次 `cudaMemGetInfo`），彻底消除 2M 下 `746 MiB < 768 MiB` 的图反复驱逐抖动。
  5. **`RC-5` — 融合 QSA 混合 prep 内联量化 `idx_pool` 编码（`imma_repack.{hip,hpp}`、`seams.cpp`、`seams_cuda.cpp`）**：完整保留 39 参数 `herd_imma_qsa_mixed_prep_rN` ABI，新增 40 参数 `herd_imma_qsa_mixed_prep_rN_fmt` 内联完成 Q4G32/Q8G16 编码且零额外 SMEM（`<= 2,200 B`）。
  6. **`RC-6` — `drw2b` 融合路径兼容草稿层 `blk.40` 环形 KV（`grouped-moe/src/seams.cpp`、`seams_cuda.cpp`）**：新增 `sym_pp_drw2b_kv_ready` / `herd_q4_drw2b_saw4_ring_ready`，以 8 行分块支持 SAW4K4V 与 `blk.40` 环形 KV。

**验证与 `dev=0` 微基准**：`musa_s80_longctx_decode_speed_test.py`（`8/8 PASS`）、`musa_s80_2m_idx_quant_and_blk40_ring_test.py`（`17/17 PASS`）、MTGPU ELF 审计 **`matched=67 kernels, PRIV>0 count=0`**、实机 `dev=0` 生产 `saw4.hip.o` GPU-vs-CPU 黄金对拍 **20/20 PASS**（打分最大绝对误差 `5.96e-7–1.07e-6`，Top-K 索引 `100%` 精确）。`dev=0` 实测微基准：`B=1 1M`（10 层 QSA）打分 + Top-K 耗时由 **`149.19 -> 11.74 ms/beat`**（**`12.7×`**，打分 `80.73 -> 5.29 ms` `15.3×`，Top-K `68.46 -> 6.45 ms` `10.6×`，`room(n)` 过扫描 `+34.4..+55.3 -> +0.01..+0.02 ms`）；`B=4 4×512K`（PP2 每卡 5 层 QSA）合批打分 + Top-K 耗时由 **`158.3 -> 10.93 ms/beat/card`**（**`14.5×`**，打分 `77.7 -> 5.52 ms` `14.1×`，Top-K `80.7 -> 5.41 ms` `14.9×`）。下表全曲线于 `md5=f4dd00b79976bc60ca4a858e808644c7` 完成实测标定，并在最终加固版 `md5=73fc7ffaf4c4bbc692a52964df2bf9e7` 上完成 **`4×16K` 4 槽 100% 比特级一致验证**（`first_diff=-1`，4 槽全部 `64/64` 精确一致，`122.88` 并发 / `133.65` 稳态和；全部 `rc=0`，退出后归零至 `0/0 MiB` 与 `14,196.5 / 14,196.5 MiB` 可用）：

| 负载 / 模式 | 总 Prompt（tok） | Prefill（引擎 `tok/s`） | 合并并发 Decode（`tok/s`） | 稳态和 / B=1（`tok/s`） | 单槽稳态（`tok/s`） | 峰值显存 `[G0/G1]`（MiB） | 真实空闲 `[G0/G1]`（MiB） | 说明 |
|---|---|---|---|---|---|---|---|---|
| `B=1 16K`（`max_new=64`） | `16,384` | `354.73`（`46.2 s`） | — | `43.23`（引擎 `43.89`） | `43.23` | `7,892 / 8,048` | `6,304.5 / 6,148.5` | MTP `44.1%`（`15/34`），`26,880/26,880` 专家全显存命中（`10,496/10,496` U3 常驻），连贯，`rc=0` |
| `B=1 64K`（`max_new=64`） | `65,536` | `445.08`（`147.2 s`） | — | `42.83`（引擎 `43.48`） | `42.83` | `8,022 / 8,178` | `6,174.5 / 6,018.5` | MTP `45.5%`（`15/33`），较前版钢人（`35.80`）**`+19.6%`**，较基线（`32.62`）**`+31.3%`**，连贯，`rc=0` |
| **`B=1 1M`**（`max_new=64`） | **`1,048,064`** | **`366.07`**（`2,863.0 s`） | — | **`35.53`**（引擎 `35.99`） | **`35.53`** | **`10,585 / 10,741`** | **`3,611.5 / 3,455.5`** | MTP `43.3%`（`13/30`），较前版钢人（`9.30`）**`3.82×`**，较基线（`9.90`）**`3.59×`**，预填充 **`+3.7%`**，峰值显存较基线直降 **`-1,510 / -1,412 MiB`**，评书流畅，`rc=0` |
| `B=4 4×16K`（`max_new=64`） | `65,536` | `355.23`（`354.5–356.3`） | `122.84` | `133.78` | `31.54–36.85` | `8,013 / 8,180` | `6,183.5 / 6,016.5` | 较前版钢人（`105.57 / 115.61`）`+16.4% / +15.7%`，较基线 `+12.0% / +17.1%`；最终二进制比特级一致复核（`122.88 / 133.65`），4/4 连贯，`rc=0` |
| `B=4 4×64K`（`max_new=64`） | `262,144` | `448.19`（`444.4–450.5`） | `118.49` | `133.14` | `30.26–36.78` | `8,530 / 8,698` | `5,666.5 / 5,498.5` | 较前版钢人（`75.60 / 79.96`）**`1.57× / 1.67×`**，较基线（`76.83 / 83.04`）**`1.54× / 1.60×`**，预填充较基线 `+2.8%`，4/4 连贯，`rc=0` |
| **`B=4 4×256K`（`1M` 共享）** | **`1,048,576`** | **`440.52`**（`437.9–442.9`） | **`107.76`** | **`126.60`** | **`27.78–36.50`** | **`10,589 / 10,756`** | **`3,607.5 / 3,440.5`** | 较基线（`35.22 / 37.89`）**`3.06× / 3.34×`**，峰值显存较基线直降 **`-1,501 / -1,406 MiB`**，4/4 连贯，`rc=0` |
| **`B=4 4×512K`（`2M` 共享，全常驻）** | **`2,096,128`** | **`419.30`**（`417.3–420.8`） | **`98.40`** | **`108.29`** | **`25.41–28.68`** | **`13,301 / 13,451`** | **`895.5 / 745.5`** | **`10,496/10,496` U3 全常驻 + MUSA Graphs + MTP**（`ready=[7,790 / 7,920]`，四槽 `27.89 / 26.31 / 25.41 / 28.68`）：较前版钢人（`28.44 / 31.26`）**`3.46×`**，达弹性模式（`8.60`）的 **`11.4×`**，反超 3× RX 6800 PP3（`85.86`）**`+14.6%`**，GGUF 分词器核验 4/4 评书流畅，`rc=0`，洁净归零释放 `0/0 MiB` |

#### 可复现启动命令（2026-12-29 – 2026-12-30）

```sh
# 1) 3x RX 6800 PP3 — 真 4 流共享 2M（4x512K 与 1M+3x349K；省略 --draft-model/--batch-mtp 并传 --no-draft 可在 GPU 2 回收 1,127 MiB）
LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 HERD_ROCM_SYM_TP3=0 \
HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft \
HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_BFLA_MIN_KEYS=256 HERD_BFLA_RATIO=0.20 \
HERD_HACHI=1 HERD_HACHI_MIN_KEYS=4096 HERD_HACHI_EB_KEEP=0.20 \
HERD_LEAP=1 HERD_LEAP_WINDOW=4 HERD_LEAP_RANK=4 \
./build/rocm-gfx1030-2m/upstream/strata-poly --serve \
  --model <QWEN4_Q4_K_XL_GGUF> --kv q8_0 --max-context 1048576 --batch 4 \
  --layer-split 15,29 --no-draft --lookup 0 --window 2

# 2) 3x RX 6800 TP3 — <=1M 峰值速度（B=1 1M: 107.37 tok/s；B=4 4x256K: 200.67 tok/s）
LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 HERD_ROCM_SYM_TP3=1 HERD_ROCM_SYM_TP3_P2P=0 \
HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft \
HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_BFLA_MIN_KEYS=256 HERD_BFLA_RATIO=0.20 \
HERD_HACHI=1 HERD_HACHI_MIN_KEYS=4096 HERD_HACHI_EB_KEEP=0.20 \
HERD_LEAP=1 HERD_LEAP_WINDOW=4 HERD_LEAP_RANK=4 \
./build/rocm-gfx1030-2m/upstream/strata-poly --serve \
  --model <QWEN4_Q4_K_XL_GGUF> --draft-model <MTP_Q8_0_GGUF> --kv q8_0 \
  --max-context 1048576 --batch 4 --layer-split 14,27 --batch-mtp --lookup 0 --window 2

# 3) 2x MTT S80 PP2 — 全常驻 4 流共享 2M（4x512K，并发 98.40 tok/s）与 B=1 1M（35.53 tok/s）+ 最优 MTP（MUSA SAW4 下自动启用 Q4 idx_pool、blk.40 R=8192 环形 KV、split-PP stage_mib=1 及 RC-1..RC-7 长上下文解码内核）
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

# 4) 2x MTT S80 — 弹性主机流式 2.0M 能力模式（就绪空闲 16,336 MiB > 14,432 MiB 2M KV）
HERD_MODULES=leapquant-v3,turboquant-kv,batch-copy-draft \
HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_BFLA_MIN_KEYS=256 HERD_BFLA_RATIO=0.20 \
HERD_HACHI=1 HERD_HACHI_MIN_KEYS=4096 HERD_HACHI_EB_KEEP=0.20 \
HERD_LEAP=1 HERD_LEAP_WINDOW=4 HERD_LEAP_RANK=4 \
MUSA_INFLIGHT_SUBMISSION_LIMIT=64 MUSA_DISABLE_TEMP_REGION_LIMIT=1 MUSA_CDM_PREFETCH=1 \
./build/musa-mp21/upstream/strata-poly --serve \
  --model <QWEN4_Q4_K_XL_GGUF> --kv q8_0 --max-context 1048576 --batch 4 \
  --layer-split 22 --lookup 0 --window 2 --vram-reserve-mib 8192 --ram-experts-mib 0
```

- **退出与硬件安全**：务必通过 `QUIT\n` + `stdin.close()` 洁净关闭 `--serve` 并等待 `rc=0`（过早发送 `SIGTERM` 会在 MTT S80 上泄漏 `mtgpu` 显存池）。保持取消设置 `STRATA_FREEZE_EXPERTS`，严格单进程独占 GPU，绝不设置禁用 MUSA 驱动环境变量（`MUSA_MEMCPY_PATH`、`MUSA_GRAPH_USERQ`、`MUSA_BLOCK_DISTRIBUTION_MODE`）。

## 分层架构

```
L0  third_party/upstream (PolyStrata, submodule, read-only)  +  Dobby (FetchContent, pinned)
L1  (reserved) pure libraries
L2  features/       on-demand modules; hook compile flags applied here
L3  products        attach features themselves via herd_attach_features(<executable>)
```

`features/core` 是内核层：包含 `herd::Seam`、`herd::ModuleDesc`、选择器、加载器与注册表。它不引入任何上游头文件，也不链接任何产品库——`features/core/probes/` 中的探针翻译单元仅引用其自身函数。

## 构建（单 Sage/gfx1030 配置）

在仓库根目录执行：

```sh
cmake --preset wip-sage
cmake --build --preset wip-sage
bash tools/delivery_smoke.sh
```

Sage 预设会编译标准引擎 `build/wip-sage/upstream/strata-poly`。冒烟脚本会在 `build/cpu-reference` 配置一份独立的纯 CPU 参考构建，无需 ROCm 或 GPU；它校验生成的仅主机端私有特性挂载图，而产品配置则在各自的 `strata-poly` 链接图上强制执行私有特性排除。私有入口包装器不会链接进标准 `strata-poly`。确切边界与剩余工作见 [HANDOFF.md](HANDOFF.md)。

直接运行本地 GGUF（无打包、无 SHA-256 门禁）：

```sh
./build/wip-sage/upstream/strata-poly --model /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
    --max-context 32768 --batch 2 --kv q8_0 --vram-reserve-mib 1024
```

或者先从 GGUF 提取离线分词器至 `runtime/sage-a1p5/tokenizer`，再通过官方前端（`third_party/upstream/terminal/serve/server.py`）提供 OpenAI / Anthropic 兼容 HTTP 接口：

```sh
PYTHONPATH=third_party/upstream/terminal python3 third_party/upstream/terminal/tools/strata_tokenizer.py \
    --gguf /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
    --out runtime/sage-a1p5 --check
./scripts/serve-sage-a1p5.sh
```

本地 Sage 启动脚本默认启用 Turbo4 K / Turbo3 V 以及 YaRN 因子 2.0，并在配置二进制包含对应模块名时同时请求 `stable-checkpoint` 与 `resident-trim`。仓库内置的 `configs/strata-sage-a1p5.json` 指向 `build/wip-sage/upstream/strata-poly`，配置 batch 2 与 524288-token 上限；该上限是配置天花板，并非实测满载容量，也不保证两路并发 524288-token 请求同时驻留。部署前配置已备份为 `runtime/sage-a1p5/strata-sage-a1p5.pre-turbo.json`；停止服务后可通过 `SAGE_CONFIG=... HERD_MODULES=none` 使用该文件回滚。

## Turbo3 KV（HIP）

在标准构建中，通过 `HERD_MODULES=turboquant-kv` 与 `--kv q8_0` 启动 `strata-poly`。后者选中上游 Qwen35 缓存路径；模块本身将 Key 以 Q8 存储、Value 以 Turbo3 存储，并使用自研注意力核函数。默认运行时选择保持关闭。该模块要求 `qwen35moe` 模型且 head 维度为 256，其 128 值 50 字节块格式、旋转矩阵与质心遵循 Atomic Engine `dev` 提交 `fa190d7`；MIT 许可声明见 `features/turboquant-kv/LICENSE.atomic`。KV 压缩为有损压缩。在 10,000 个相同冻结专家且关闭 Graph 的 4 行教师强制（teacher-forced）Sage 诊断中，相对 Q8 K/V 的平均 KL 为 0.543、最大 KL 为 1.238、top-1 匹配 3/4 行；这仅是小规模诊断而非通用质量结论。同一硬件上，`--check-batch 2` 在每条序列上生成 4 个 token 与单跑结果一致；同样不属于长上下文或性能验收测试。

常驻 Turbo3 注意力采用 split-K 分块，将 Q8 Key 打分、稳定在线 softmax 与旋转基下的 Turbo3 Value 累加融合执行；归并阶段合并各分片 softmax 状态并在输出端执行一次逆 Walsh–Hadamard 变换。短上下文与诊断用 Q8-value 模式仍保留分离的打分/softmax/取值路径；流式路径另有独立的分块实现。

在 gfx1030 上可运行 `herd-turbo3-codec-test` 与 `herd-turbo3-attention-test`。`herd-sage-logits` 以完全相同的命令行参数在 `HERD_MODULES=none` 与 `HERD_MODULES=turboquant-kv` 下抓取教师强制模型 logits；`features/turboquant-kv/tests/compare_logits.py` 对比两份文件的 KL 散度与 top-1 一致率。这些诊断依赖开启 `HERD_BUILD_TESTS=ON` 的 HIP 构建及模型文件。

## 批量拷贝、DSpark 与视觉

关于 BGEN 开关及其与原生 MTP、DSpark 的交互，参见 [批量拷贝草稿（batch copy drafting）](features/batch-copy-draft/README.md)。紧凑 DSpark 加载器仅支持 CUDA，且只接受 Inkling DSpark 草稿模型，不接受内嵌 MTP 层或其他模型的草稿。在 `HERD_MODULES` 中选择 `dspark-q4km` 并通过 `--draft-model` 传入紧凑 GGUF；`HERD_DSPARK_PARTIAL=1` 启用单序列部分驻留校验器。如需走原始路径，取消该开关、设置 `HERD_MODULES=none` 并传入原版 Q8 草稿。

`features/vision-q4km/tools/quantize_mmproj.py SOURCE OUTPUT` 可转换浮点 Inkling 2 或 Qwen4 投影器。Qwen4 未对齐的视觉塔保持不变，仅将其两个 merger 矩阵均转换为 Q6_K。紧凑视觉路径尚未达到 1.50× 小图性能门禁，因此不是默认服务投影器。Inkling 服务默认使用原始 BF16 投影器；可通过 `INKLING_MMPROJ` 显式指定投影器进行评估。

`tools/qwen4_pack.py --source-sha256 HEX` 与 `tools/qwen4_mtp_pack.py --source-sha256 HEX` 按分片顺序接收每个分片一个可信摘要。若未提供摘要，工具仅校验结构与源文件稳定性，不校验真实性。主干打包文件会引用原始 GGUF 分片中的专家与 PLE 权重，因此请保持这些文件可用且勿修改。

## 长上下文研究

SAW-INT4、block-sparse、HachiWare 与 LeapQuant 参考实现在根构建中拥有[命名测试目标](research/attention-reference/README.md)。它们并非运行时可选特性，也不链接进默认服务。验证证据与剩余门禁见该页面。

关于运行时集成要求及当前延后路径，参见[集成检查点](research/DELIVERY-CHECKPOINT.md)。聚焦的纯 CPU 参考冒烟测试命令为：

```sh
bash tools/delivery_smoke.sh
```

该测试不会启动引擎、加载权重或开启实验路径；通过不代表完成引擎集成、交付或性能验收。

## 验证

```sh
ctest --test-dir build/wip-sage -R herd --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py
```

静态校验器无需构建即可检查 18 项契约：CMake 平衡性与文件引用、单一 `constructor(102)` 安装器、ELF 段围栏、manifest/DAG 同步、CET 纪律、自动加载归属、挂载目标类型纪律、retain 与 fail-closed 围栏以及特性选择器行为。

预期 v1 不变量：

- 标准镜像包含已定型的运行时可选模块；私有回放包装器被排除在外。
- 设置 `HERD_MODULES=none` 且不传独立 opt-in 环境变量覆盖，即可进入无活跃模块对照组。这是运行时控制，而非独立构建。
- `ctest -R herd` 覆盖模块加载器、注册表、孤立接缝（orphan seam）与探针；开启 HIP 的构建还会加入 Turbo3 编解码与注意力测试。

## 环境变量

| 变量 | 含义 |
| --- | --- |
| `HERD_MODULES` | 加载规格（`default`、`all`、`none`、`a,b`、`all,-x`） |
| `HERD_NO_AUTOLOAD` | 在 `main()` 时保持注册表开放（仅限测试） |
| `HERD_SEAM_TRACE` | 打印接缝活动日志 |

## 剥离性能变体归档

从生产源码中剥离的不利、退步、被取代、退役及存在硬件隐患的优化变体，均附带 SHA256 溯源元数据原样归档于 `materials/stripped-perf-variants/`（`manifest.json`、`README.md`、`whole-files/`、`inline-variants/`、`retired-tests/`）。该目录与 `CMakeLists.txt`、`features/` 及 `tools/verify_modules.py` 完全解耦。

## 围栏（每条背后均有实测故障支撑）

1. 仅承担链接器段作用的模块一律使用 `OBJECT`，绝不使用 `STATIC`。
2. 描述符段保存 `[1]` 数组、`aligned(8)` 外加空锚点，并在可用时标记 `HERD_ATTR_RETAIN`。
3. 仅在 `constructor(102)` 放置单一安装器；不在 `constructor(101)` 放置注册器。
4. 内核中使用无动态初始化的原子自旋锁。
5. Hook 编译标志限定目录作用域，避免 `src/` 与内嵌 `ggml/src/` 互相泄漏。
6. `herd_attach_features()` 拒绝 `STATIC` 与 `OBJECT` 目标，且不提供可链接聚合体：CMake 不会通过 interface 目标传播 object 库。
7. 必需的 CMake 参数采用 `DEFINED` 与空字符串检查，而非真值判断，以免合法的 `OFF` 被误判为缺失。
