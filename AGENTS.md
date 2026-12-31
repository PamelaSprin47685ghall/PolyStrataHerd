# PolyStrataHerd 代码收紧与模块化重构计划（Pass 2 · 可执行版）

> **前提**：Pass 1（`d0daea4` + `2d1f303`）已将 559 个 env 中的 **446** 个折叠归档至 `materials/stripped-perf-variants/`（12 个整文件、6 份 `.inc`、347 个退役测试），`features/` 内 `#if 0` 已清零。本计划**不重复 Pass 1**，也不新建第二套归档目录；所有新剥离项继续遵循 `materials/stripped-perf-variants/` 约定。

## 1. 现状实测基线（Phase 0 只读盘点已完成）

| 维度 | 实测数据 | 说明 |
| --- | --- | --- |
| 最新基线提交 | `5ec0cff` | 改动集中在 `imma_repack.{hpp,hip}`、`seams.cpp` 及 `turboquant-kv/`（`saw4.hip` +2347、`seams_cuda.cpp` +887、`idx_pool_quant.hpp` +416、`b1_vmm_lease.hpp` +364），拆分必须保护 |
| `grouped-moe/src/` 总量 | 48 文件 / **117,314 行** | 3 个单体占 88,430 行（75.4%）；约 20 个 `rocm_*.{hpp,hip,cuh}`（18–274 行）已模块化 |
| 其余大文件 | `gdn_leap.hip` 10,260 / `attention_overhaul.hip` 7,623 / `saw4.hip` 6,291 / `hachi_attention.hip` 5,885 / `seams_cuda.cpp` 5,509 | 集中于 `leapquant-v3` 与 `turboquant-kv` |
| `getenv` 分布 | 40 处命中（**13** 已走 `herd::parse_strict_01_getenv`，**27** 处裸 `std::getenv`） | `<herd/env.hpp>` 已在 26 个文件落地 |
| 测试与缓存 | **344** 个非 `.pyc` 测试（**160** 个 `musa_wave_*`/`rocm_wave_*` 历史波次测试，**184** 个其他）；仅 **69** 个唯一 `tests/...` 路径被 `features/*/CMakeLists.txt` 引用（共 `116` 处 `add_test(`）；另有 **166** 个 `.pyc`（**114** 个孤儿陈旧） | 分布：`grouped-moe` 145(+112 pyc)、`turboquant-kv` 75(+30)、`leapquant-v3` 37(+19)、`batch-copy-draft` 8(+5) |
| 静态路径锁 | **771** 处 grep 命中（主要来自上述未接线历史波次测试） | 先迁走非核心测试即可大幅消解 |

### 关键纠偏：`musa_sym_tp2` 与 `imma_gr_u4_asym` 不是孤儿文件

- **`musa_sym_tp2.{hpp,hip}`（273 + 2,975 行）仍被活跃引用**：
  - `features/core/include/herd/env.hpp:147`、`features/batch-copy-draft/src/seams.cpp:98,102,106,511-570`
  - `features/grouped-moe/CMakeLists.txt:10,46`、`decode.cu:7`
  - `features/grouped-moe/src/seams.cpp:11,870,919,1198,1590,2134,2561,2849,3087,4009,4118,4160,4235,14475-14945`
  - **裁决**：不能整文件删除；只做边界隔离（从 `seams.cpp` 抽出对称 TP2 分发），除非另行确认 ROCm 也不再需要 `rocm_sym_tp2_*`。
- **`imma_gr_u4_asym.{hpp,hip}`（654 + 3,575 行）仍被活跃引用**：
  - `features/grouped-moe/CMakeLists.txt:10,46`、`decode.cu:4`、`imma_u4_experts.hip:2`
  - `features/grouped-moe/src/seams.cpp:9,5289,5322,5354,5390,5439,5466,5482,5487`
  - 3 个活跃测试：`musa_wave_cdm12c_unsigned_dp4a_test.py`、`musa_wave_x16c_gr_u4_asym_vgpr48_test.py`、`musa_wave_x2_gr_u4_asym_0shfl_test.py`
  - **裁决**：先按现行调用点保留为独立可选 TU；若后续确认生产不再走 `asym` 分支，再连同 8 处调用与 3 个测试一并归档至 `materials/stripped-perf-variants/`。

## 2. 执行原则（DRY & KISS）

1. **每波只动一类变更**：清理缓存、收拢 `getenv`、拆 host `seams.cpp`、拆 `.hip` 核文件严格分波提交，禁止混交。
2. **热核只搬不改**：对 `.hip` 中的 `__global__` 核函数保持签名、模板参数、编译选项不变，避免 `mtgpu` LLVM PHI 爆炸（O-24）、`48V/64V` / `3072B` 悬崖及 `has_barrier` SplitKick（`+29 us`）。
3. **保护 `third_party/upstream` 与 7 道 Chesterton 栅栏**：只读 submodule 零改动；`features/core` 禁含上游头文件；保持 `cmake/HerdFeatureModule.cmake` 的 `OBJECT` 库、`constructor(102)`、fail-closed 规则。
4. **静态锁先处理再搬文件**：以下 12 个重度锁定旧路径的活跃测试是拆分 `grouped-moe` 前的主要合同点，拆文件时同步更新其源路径列表或抽取 `load_grouped_moe_sources()`：
   - `rocm_wave_r10c_mixed_repack_test.py` (51)、`rocm_wave_r9b_gr_r16_and_lmhead_moe_isa_test.py` (37)、`rocm_wave_r7_dense_r8r16_and_router_r16_test.py` (36)、`rocm_wave_r10a_moe_r16_test.py` (36)
   - `musa_wave_x3_dev_embed_drw3_test.py` (20)、`musa_wave_h_l2_test.py` (20)、`musa_wave_m10r1a_r3a_moe_lpt_and_evdr_test.py` (18)、`musa_wave_f_roofline_test.py` (17)
   - `rocm_wave_r4_gdn_o07_and_inline_parity_test.py` (15)、`musa_wave_o20_streamrot_harness_test.py` (14)、`rocm_wave_r21b_tp3_geometry_kernels_test.py` (13)、`turboquant-kv/tests/musa_s80_longctx_decode_speed_test.py` (12)

## 3. 分波可执行清单

### Wave 1 — 测试瘦身与缓存清理（预计 1 次提交，先消解大部分静态锁）

> 目标：非核心测试全部迁至 `materials/stripped-perf-variants/retired-tests/`，核心目录 `features/*/tests/` **只留 DRY & KISS 的精华测试**。

- **动作 1.1 — 清理孤儿缓存**：删除 **114** 个孤儿陈旧 `.pyc`（遍历 `features/*/tests/**/__pycache__/*.pyc`，若上两级无同名 `.py` 则删）。
- **动作 1.2 — 三档分级迁移（344 个非 `.pyc` 测试）**：
  1. **必留核心（Core Keep）**：
     - 被 `features/*/CMakeLists.txt` 或根 `CMakeLists.txt` 引用的 **69** 个测试文件（对应 `116` 处 `add_test(`）；
     - `tools/verify_modules.py` 硬锁的 `features/core/tests/herd_orphan_seam_test.cpp` 与 `herd_module_loader_test.cpp`；
     - `5ec0cff` 近期活跃回归测试（如 `b4_vmm_multi_slot_lease_test.py`、`musa_s80_2m_idx_quant_and_blk40_ring_test.py`、`musa_s80_longctx_decode_speed_test.py`、`musa_wave_b2_qsa_contract_test.py`、`hachi_r32_fastpath_cuda_test.cu`）；
     - 少量覆盖关键不变量的纯行为/parity 合同（跨后端 `rocm_tp3_*`、协议/矩阵测试）。
  2. **迁出归档（Archive to `materials/stripped-perf-variants/retired-tests/<feature>/`）**：
     - 未被 CMake/CTest/CI 引用的 **160** 个 `musa_wave_*` / `rocm_wave_*` 历史波次审计脚本（除上面显式保留者外）；
     - 其他仅锁历史源码正则、已归档开关或重复验证同一契约的冗余脚本。
  3. **合并重复（Consolidate DRY）**：同一算子/契约若存在多个高度重叠的存活 Python 检查脚本，收敛为单一最小测试并归档其余副本。
- **动作 1.3 — 同步更新台账**：更新 `materials/stripped-perf-variants/manifest.json` 与 `README.md` 的 `retired-tests/` 计数与 SHA256。
- **验收门禁**：
  - `PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py`（`21/21 PASS`）
  - `ctest --test-dir build -R herd --output-on-failure`
  - `git -C third_party/upstream status --porcelain` 为空
  - 复核残留静态路径锁命中数（预期从 `771` 大幅下降）

### Wave 2 — 收拢剩余 27 处裸 `std::getenv` 到 `<herd/env.hpp>`（预计 1 次提交）

精确目标清单（已剔除 13 处已使用 `herd::parse_strict_01_getenv` 的行）：

| 文件 | 行号 | 变量 | 迁移方式 |
| --- | --- | --- | --- |
| `features/grouped-moe/src/seams.cpp` | `:405` | `HERD_ALLOW_IMMA_WITH_DUMP` | `herd::parse_strict_01_getenv` |
| `features/leapquant-v3/src/gdn_leap.hip` | `:145, :7659, :9355` | helper / `HERD_LEAP` / `HERD_MUSA_PROFILE_GDN_STEP` | 复用 `herd/env.hpp`（bool/mode） |
| `features/turboquant-kv/src/attention_overhaul.hip` | `:7134, :7162` | `HERD_MUSA_QSA_SPLIT_STEP` / `HERD_MUSA_QSA_DIRECT_MAX_KEYS` | int helper（复用 `herd/env.hpp`） |
| `features/turboquant-kv/src/bfla_prefill.hip` | `:40, :719, :724` | helper / `HERD_BFLA` / `HERD_BFLA_RATIO` | 复用 `herd/env.hpp` |
| `features/turboquant-kv/src/hachi_attention.hip` | `:3990, :4003, :4104, :4119, :4135, :4149, :4150` | helpers / `HERD_HACHI` / `HERD_HACHI_RANK` / `AUTO_ROUTE` / `SCB_HEAD` / `EB_HEAD` | 复用 `herd/env.hpp` |
| `features/turboquant-kv/src/hachi_ink.cu` | `:365` | `HERD_SEAM_TRACE` | `herd::parse_strict_01_getenv` |
| `features/turboquant-kv/src/qsa_fp16_musa.hip` | `:83` | `HERD_MUSA_QSA_SPLIT_STEP` | 与 `attention_overhaul.hip` 共享同一 helper（DRY） |
| `features/turboquant-kv/src/seams.cpp` | `:1132, :1252` | `HERD_TURBOQUANT_DIAG_Q8` / `HERD_TURBOQUANT_DIAG_V` | `herd::parse_strict_01_getenv` |
| `features/turboquant-kv/src/seams_cuda.cpp` | `:664, :669, :678, :1356, :2204` | `HERD_SAGE_HACHI_VMM` / `HERD_QWEN4_HACHI_VMM` / ext list / `HERD_BLK40_RING` / `HERD_MUSA_PROFILE_QSA` | 统一走 `herd/env.hpp` |

- **验收门禁**：
  - 裸 `std::getenv` 数量归零（仅 `features/core/include/herd/env.hpp` 内部保留）
  - `PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py`（`21/21 PASS`）
  - `ctest --test-dir build -R herd --output-on-failure`
  - 保持现有默认行为与非法值 fail-closed 语义完全一致（数值型 env 走严格数值解析，不强转 `0/1`）

### Wave 3 — 拆分 `features/grouped-moe/src/seams.cpp`（20,990 行 → 4–5 个清晰 host TU）

> 该文件 `0` 个 `__global__` 核，不受 `mtgpu` 设备 VGPR/SMEM 悬崖影响，是性价比最高、风险最低的主文件瘦身目标。

按已实测的函数锚点切分（保持 `features/grouped-moe/CMakeLists.txt` 显式列出 `OBJECTS`）：

1. `seams_musa_moe_host.cpp`：MUSA MoE/GEMV host 适配（锚点 `:1156 musa_moe_host`、`:1637 musa_gemv_pair_seam` 等）
2. `seams_qwen4_gr_attn.cpp`：Qwen4 GR/attention/draft 胶水（锚点 `:4888 q4_moe_sum_later`、`:5204 q4_gr_make_desc`、`:5776 q4_gr_read_musa`、`:6140 q4_attn_draft_2row`、`:6254 q4_mul_sigmoid_q8_1_seam`）
3. `seams_musa_sym_pp.cpp`：MUSA PP=2 Tik-Tok 调度（锚点 `:10115 musa_single_gpu_run_rows`、`:10841 musa_sym_pp_read`、`:13588 musa_sym_pp_draft_many`、`:14152 musa_sym_pp_window`、`:17449 musa_sym_pp_bgen_mtp_tiktok`）
4. `seams_rocm_dispatch.cpp`：ROCm TP2/TP3/GDN 胶水（锚点 `:71 herd_rocm_try_attn_value_split`、`:3796 rocm_route_r4`、`:14475 rocm_sym_tp2_engine_load`、`:14596 rocm_sym_tp2_window`、`:14945 rocm_sym_tp2_step4`、`:15160 rocm_gdn_hook`）
5. `seams.cpp`（瘦身后仅保留注册、Dobby hook 安装、公共上下文与转发入口）

- **同步处理**：为上述 12 个读取 `seams.cpp` 的静态测试提供最小公共 helper（如聚合 `grouped-moe` host 源），避免每拆一个文件就改 12 遍正则表达式。
- **验收门禁**：
  - 本地 `verify_modules.py` `21/21` + `ctest --test-dir build -R herd --output-on-failure`
  - 保留 `seams.cpp` 关键静态合同（`rows_of_ = nullptr` 顺序、Dobby hook 安装器唯一 `constructor(102)`）
  - `.181` 与 `.71`/`.50` 编译链接通过（`ninja -j1 strata-poly`）

### Wave 4 — 拆分 `imma_u4_experts.hip` (34,957 行) 与 `imma_repack.hip` (32,483 行)

> **高敏感波次**：两文件合计 **305 个 `__global__` 核**（155 + 150）、**178 个后端 `#if`**。先拆 host wrapper 与完全独立的低耦合核族，每次只拆 1 个域，**严禁改核体**。

**4A. `imma_u4_experts.hip`（155 `__global__`, 76 `#if`）**：
- 优先剥离尾部独立 host 调度区（`:28317`–`:34957`，含 `imma_pack_u4_smooth_matrix`、`imma_register_u4_experts`、`imma_u4_dense_decode_from_ph128_r3`、`imma_u3_lmhead_argmax_top4`、`imma_u4_dense_decode`、`imma_u4_shared_gate_up_swiglu`、`imma_launch_moe_shared_gu_only_r2`），再按算子域组织为同 TU `.cuh` 或独立 `.hip`：
  - `imma_u4_moe_gu_down.{cuh,hip}`（MoE `gu_sk2` / `down_fw256` / `quant_h512` 族）
  - `imma_u4_dense_wo.{cuh,hip}`（Dense `wo_256cta` / `perhead128` 族）
  - `imma_u4_lmhead.{cuh,hip}`（`lm_head` `r1/r2/r3 persist128` 与 `argmax_top4` 族）
  - `imma_u4_shared.{cuh,hip}`（Shared expert 独立核与打包工具）

**4B. `imma_repack.hip`（150 `__global__`, 102 `#if`）**：
- 尾部 host 调度区集中在 `:23845`–`:32483`（`imma_register_decode_scratch`、`imma_u8_router_and_shgate`、`imma_gr_down_k4_seg_and_up_gate_mean`、`imma_mixed_u4u8_decode_r1`、`imma_mixed2_gdn_conv_gates_r8`、`imma_quant_compact_u8_gdn_scratch`、`imma_u8_prefill_multi`、`imma_u8_eh_concat_compact_4096_ptrs`、`imma_gr_graph_overlap_enabled`）。
- 按域切分为：
  - `imma_repack_quant.{cuh,hip}`（`fast_quant*` / `quant_r2_u32` / repack 工具）
  - `imma_repack_gr.{cuh,hip}`（`GR prep / down / up` 族）
  - `imma_repack_router.{cuh,hip}`（`router_128cta` / `shgate` 族）
  - `imma_repack_gdn_qsa.{cuh,hip}`（`mixed2/mixed4`、`gdn_conv`、`prefill_multi` 族）

- **编译器保命门禁（任一失败立即回退该子波）**：
  - 若拆分导致跨 TU 内联失效、VGPR 上涨（尤其跨过 `48V` / `64V`）、SMEM 越 `3072B`、`priv != 0`、`atom != 0` 或 `has_barrier` 翻转，立即回退改用同 TU `#include` `.cuh` 组织（零 codegen 风险、同样大幅提升可读性）。
  - 必须对比拆分前后 `tools/elf_note_audit.py` 输出（核心热核八项字段零漂移）。

### Wave 5 — `leapquant-v3` 与 `turboquant-kv` 大文件对等整理

- 仅按同一“同 TU `.cuh` 优先 / 独立核拆 `.hip`”原则整理 5 个 >5k 行文件：`gdn_leap.hip` (10,260)、`attention_overhaul.hip` (7,623)、`saw4.hip` (6,291)、`hachi_attention.hip` (5,885)、`seams_cuda.cpp` (5,509)。
- 保护 `5ec0cff` 刚落地的 `saw4.hip`、`idx_pool_quant.hpp`、`b1_vmm_lease.hpp` 路径。
- **验收门禁**：同 Wave 4（ELF 零漂移 + `verify_modules.py` + CTest + 对应后端回归）。

### Wave 6 — 文档对齐与全仓终验封版

- 更新 `materials/stripped-perf-variants/README.md` 与 `manifest.json`（仅在有新增归档时）。
- 清理 `AGENTS.md` 中已被 Pass 1 淘汰的过时开关指引（保留所有硬件红线与历史证伪表）。
- 全仓终验：
  1. `git -C third_party/upstream status --porcelain` 为空
  2. `PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py`（`21/21 PASS`）
  3. `ctest --test-dir build -R herd --output-on-failure`
  4. 裸 `std::getenv` 在 `features/{grouped-moe,leapquant-v3,turboquant-kv}/src/` 归零
  5. `tools/elf_note_audit.py` 确认核心热核资源零漂移
  6. 三端抽检：MUSA `.181`（`X101+X103` `0-ULP` + `beat_us` 无回退）、ROCm `.71`/`.50`（既有回归绿灯）、CUDA（若变更触及 `.cu`）

## 4. 回退与风险控制

- **单波单提交**：Wave 1 / 2 / 3 / 4A / 4B / 5 / 6 各自独立 commit，异常直接 `git revert`。
- **首选 `.cuh` 分域、慎拆独立 `.hip` TU**：在 `mtgpu` 上，把同一 TU 的 30k 行拆成多份 `.cuh` 由主 `.hip` 聚合，能立刻获得模块化可读性且零跨 TU codegen 风险；只有完全自包含的核/host 代码才拆独立编译单元。
- **严禁触碰未核实的跨后端路径**：`musa_sym_tp2`、`imma_gr_u4_asym` 在确认零生产/测试依赖前一律保留。

## 5. Pass 2 完成台账（Waves 1–6 · 已推送 `origin/main`）

| 波次 | 提交 | 变更与实测结果 |
|---|---|---|
| Wave 1 | `3999af7`, `a8b92f1` | 清理 `114` 个孤儿 `.pyc`；`git mv` 归档 `155` 个未接线历史波次测试至 `materials/stripped-perf-variants/retired-tests/`；`manifest.json` 与 `README.md` 对齐 `502/502`（SHA256 零失配） |
| Wave 2 | `88ff0bd`, `9d30a3e` | 实测 `25` 处裸 `std::getenv`（原文档误记 `27`）全部收拢至 `<herd/env.hpp>`（补齐 `parse_strict_toggle_*`、`parse_strict_float_exclusive_min_*`、`env_positive_int_clamped`）；恢复 `bfla_prefill.hip` 并通过 `g++ -std=c++17 -Wall -Wextra -Werror` 单测；裸 `std::getenv` 归 `0` |
| Wave 3 | `78b6c52`, `11f4120`, `ed26a0d` | `features/grouped-moe/src/seams.cpp` 按 `depth=0` `#if` 边界拆出 `5` 个同 TU `.inl`（`20,982 → 4,448` 行，字节级回环一致 `1,032,553/1,032,553`）；新增 `features/grouped-moe/tests/seams_loader.py` |
| Wave 4A | `358e1dc`, `ab0bfde`, `a98a7ee` | `imma_u4_experts.hip` 拆出 `6` 个 `#if_delta=0/#if_min=0` 同 TU `.cuh`（`34,957 → 404` 行，`1,646,164B` 字节级一致） |
| Wave 4B | `7d1c815`, `ab0bfde`, `a98a7ee` | `imma_repack.hip` 拆出 `5` 个 `#if_delta=0/#if_min=0` 同 TU `.cuh`（`32,483 → 427` 行，`1,564,137B` 字节级一致） |
| Wave 5 | `5b2facb`, `14aa462` | `gdn_leap.hip` (`10,241→5,307`), `attention_overhaul.hip` (`7,606→3,325`), `saw4.hip` (`6,291→1,060`), `hachi_attention.hip` (`5,842→1,341`), `seams_cuda.cpp` (`5,509→3,652`) 拆出 `23` 个 `#if_delta=0/#if_min=0` 同 TU `.cuh`/`.inl`（全部 UTF-8 字节级回环一致，完整保护 `5ec0cff`）；`seams_loader.py` 排除预存在 `saw4_prefill_gemm.cuh` |
| Wave 6 | 本提交 | 终验门禁：`third_party/upstream` 干净；`verify_modules.py` `21/21 PASS`；裸 `std::getenv`=`0`；孤儿 `.pyc`=`0`；`retired-tests`=`502/502` |

### 未在本机验证的残留项
- `ctest --test-dir build -R herd`：本机 `build/CTestTestfile.cmake` 不存在，未运行。
- 远端硬件与 ELF 审计（`tools/elf_note_audit.py`、`.181` MUSA `X101+X103`、`.71`/`.50` ROCm）：本机不可达，未运行。
