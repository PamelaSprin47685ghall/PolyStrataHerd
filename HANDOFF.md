# PolyStrataHerd · `wip/2026-12-05` 统一交付文档

## 1. 基线与分支身份

- **唯一交付分支**：`wip/2026-12-05`（从 `origin/main` `898c3f3` 起建，语义合入 `.50`、`172.24.14.184`、`.71` 三端全部已验证成果，剔除失败代码与证据，只保留失败教训/逻辑）。
- **上游子模块**：`third_party/upstream` 锚定至最新官方 `simplexai-labs/PolyStrata` `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`（`git -C third_party/upstream status --porcelain` 为空，零源码修改）。
- **本轮交叉移植（提交 `35f8292` + 后续证据补充）**：以 Qwen4（`Qwen4-35B-A3B-UD-IQ2_M` 合并单文件）与 LFM2（`LFM2.5-8B-A1B-UD-IQ4_NL`）为第二/第三架构，把 cuda-sm86 已验证优化向非原生架构推广；全部 fail-closed，无静默半压缩：
  - `grouped-moe/src/seams.cpp`：`moe_card` 准入从 Qwen35/Inkling2 扩展至 Qwen4/LFM2（CUDA-only `dynamic_cast`，HIP 构建不变）；`verify_modules.py` grouped-moe `src/seams.cpp` pin 已同步刷新。
  - `batch-copy-draft/src/{decode.cpp,seams.cpp,decode.hpp}`：新增 `generic_decode()`（Qwen4/LFM2 专用 cohort 路径：原生 `step_snap_` 快照 + `cohort_keep` 回滚，不调用 Qwen35 verifier/`hachi`/`leapquant` 批量验证器）；`serve()` 的 verifier-scratch 拒绝门对 generic 路径豁免。**LFM2 实测命中**（704/704 全驻留：trace `proposed=6 offered=2 accepted=2`，rewind 回滚正确，输出与 none 逐位一致）；**Qwen4 未命中**——实测仅 2221/10496 专家驻留（`all_cached()==false`），BGEN 回退原生路径、输出与 `none` 逐位一致但零 trace，需大显存复验命中。
  - `leapquant-v3`：`gdn_leap.hip` 全链路新增 `output_sigmoid`（Qwen4 用 sigmoid，Qwen35 保持 SiLU），`gdn_leap_gpu_test.cpp` 新增 `test_sigmoid_output_gate`（CUDA 实测 `rel_l2=0.000232138` PASS）并给 `leap_gdn_prefill_fp32` 旧调用点传 `false` 保持逐位一致；新增 `src/seams_qwen4.cpp`（Qwen4 `recurrent_floats`/`alloc_caches`/`gdn`/`save_layer` 4 seam，`alloc` 后立即 `rebind`），`CMakeLists.txt` 增加 `HOOK_UPSTREAM_TUS src/poly/qwen4.cpp`。
  - `turboquant-kv/src/seams_cuda.cpp`：新增 Qwen4（dense 且 `--kv q8_0` 才压缩；QSA/indexer/`kv_ring`/`basinkv` 回原路径）与 LFM2（`--kv q8_0` 且 `head_dim==128` 才压缩）5 seam；LFM2 当前实测模型 `head_dim=64`，门控恒走原路径（`--kv q8_0` 下与 none 逐位一致，属已声明 N/A）。
  - `qwen4-sm75-routed/CMakeLists.txt`：`herd_declare_unavailable_feature` 后补 `return()`，未启用时不再继续声明 feature。
- **全量 ABI 语义重审计**：随上游 `d62dfac → df2c3ff30` 同步完成全部 L2 模块的符号与 ABI 适配（未盲刷 pin）：
  - `features/core/src/herd_patch.cpp`：`kMaxSeams` `64 → 128`，消除全模块同装（Inkling 9 模块 66 seam / TurboQuant 9 模块 72 seam）时表满 abort。
  - `features/batch-copy-draft/src/seams.cpp`：移除已从上游删除的 `Lines::pop` dead hook；`parse_gen` 适配新增参数 `std::vector<uint64_t>& img_keys, const Tokens* bin_ids`；`Session` 布局偏移经反汇编核对更新为 `pieces_offset=0x48a0`、`co_read_offset=0x48e8`、`co_done_offset=0x4900`；`generate_symbol` 适配 lambda 编号 `EUliE1_`。
  - `features/grouped-moe/src/seams.cpp`：`Engine::lin_raw` 适配新增 `bool xq_is_half`（Metal 路径透传回落）；`Engine::moe_card` 适配新增 4 参 `(defer_active, prev_il, prev_pass, defer_cur)`；新增 `swiglu_clamp_q8_rows` seam，避免上游 `fused_swiglu_q8` 在 HIP `gate_up_fused` 已写 `q8_` 后重复计算。
  - `features/inkling-expert-handoff/src/decode.cpp` & `projection.cpp`：CPU experts 新增 `tmac_gate/up/down` 回退保护（不破坏 `--cold-lut`/`--cold-q2-lut`）；`serve_bell` 适配 `bell_job(ring)` 签名与 `bell_defer_` 回退。
  - `features/dspark-q4km/src/seams.cpp` & `partial.cpp`：排除原生 `ds2_`（DFlash2）与 `ds_new_dspark_`（`markov_w2`），适配 `ds_heads_` 与 VMM 预分配的 `L.keys/L.vals`，`eligible()` 增加 `defer_rank < 0` 约束。
  - `features/turboquant-kv/src/seams.cpp` & `tests/saw4_codec_test.cpp`：显式拒绝 `--basinkv`（不与常驻 TurboQuant 静默混用）；`saw4_yarn_test.hpp` 改用 `<herd_gpu/runtime.hpp>` 并在 CUDA 下按平台隔离 HIP-only YaRN+SAW 融合测试。
  - `tools/verify_modules.py` & `CMakeLists.txt` & `CMakePresets.json` & `features/CMakeLists.txt`：统一注册 HIP `wip-sage`、CUDA `cuda-sm86`（含全 10 个 CUDA 模块）、CUDA `cuda-sm75-qwen4`（`strata` + `qwen4-sm75-routed`）三套配置，21/21 静态/构建契约检查全过。

## 2. 已合入的成功改进（全部进入统一源码树与对应单一二进制）

### A. `.50`（RX 6800 / ROCm `wip-sage` 主线）
- `batch-copy-draft`：K-098 动态尾部 pacing（`policy.hpp`、`seams.cpp`）、K-105 图外等待优化（`decode.cpp` 提前输入复制与已映射 KV 快径）。
- `grouped-moe`：K-087 多行路由 Gate+Up+SwiGLU+Q8_1 融合（`R=3..16`）、K-092 weight-hoisted down 投影与共享专家 `epilogue.cuh`、K-111/K-115 IQ3 17..64 行与 IQ2_XS/IQ2_S prefill 核（`prefill.hip`、`seams.cpp`）。
- `leapquant-v3`：K-101 GDN chain+sliced verifier 优化与对称回归测试（`gdn_leap.hip`、`gdn_leap_gpu_test.cpp`）。
- `turboquant-kv` + `yarn-rope`：K-077 融合 Q-RoPE+H128 与联合 K/V SAW4 存储（`yarn_rows_device.cuh`、`saw4_yarn_engine_probe.*`）、K-100 多 Q 共享 KV SAW4 扫描与归并（`attention_overhaul.hip`、`saw4_scan_test.cpp`）、K-115 Hachi 每引擎投影流 + 连续 BO unmap 合并（`hachi_attention.hip`、`vmm_kv_plane.hip`、`seams.cpp`）、K-119/K-121 逐位等价 SAW4 HSS prefill GEMM（`saw4_prefill_gemm.cuh`）。
- 研究文档：`research/STAGE3-PHASE7-FINAL-SQUEEZE.md`、`research/STAGE3-PHASE8-DISPATCH-FUSION.md`。

### B. `172.24.14.184`（RTX 3070 Ti `cuda-sm86` / Inkling-2 主线）
- `inkling-expert-handoff`（K-091/094/103/107/118/120）：不可变 pinned mirror 专家所有权、多行 AVX2/AVX-512 CPU 专家解码、对齐字读 Q8_0 `dense.cu`、BF16 `control.cu` 复用归一化输入、doorbell 轮询节流。
- `inkling-q8-kv`（K-102/103）：真多槽 48-visit 混合 FP16/Q8_0 KV（`rows.cu`、`seams.cpp`、`provider_conflict.py`），并与 `turboquant-kv` 冲突时 fail-closed 拒载。
- `dspark-q4km`（K-112）：部分驻留 DSpark Q4_K_M/Q8_0 投机验证与精确回滚（`partial.cpp`，需显式 `HERD_DSPARK_PARTIAL=1`）。
- `grouped-moe`（K-094/107）：CUDA Inkling2 prefill-only 门控（`HERD_GROUPED_MOE_INKLING_PREFILL_ONLY=1`）与 `lm_head.cu` 回归测试。
- `vision-q4km/tools/inkling_embedding_oracle.py`：视觉嵌入独立对比工具。

### C. `.71`（RTX 2080 Ti `cuda-sm75-qwen4` 主线）
- `qwen4-sm75-routed`（K-090/K-114 独立 QA 通过）：针对 `strata`（`STRATA_GEOMETRY=q4_lite`）`sm_75` 的融合路由专家 mode-8 seam（仅在 Turing `sm_75`、非 stride、支持的 pack 类型与 2048×512 几何激活）。
- `tools/qwen4_pack.py`、`tools/qwen4_mtp_pack.py`、`tools/test_qwen4_pack.py`：`q4_lite` 离线打包器与 MTP 打包器（含 `shard2` 误传 fail-closed 加固）。

## 3. 失败项处置（已彻底清除代码与证据，仅保留此处逻辑与教训）

1. **`rerot`（`rerot-live-experiment` 分支及 `features/rerot/`、`tools/rerot/`）**：用户裁定彻底作废。不合入、不备份。教训：跨请求重帧与 frozen-epoch 方案复杂度极高且在已有 `batch-copy-draft` + Hachi VMM 体系下无净收益，后续禁止复活。
2. **旧 `features/dflash2/` 与 `tools/verify_dflash2.py`**：在 Sage-A1P5 上结构性净负（0.877–0.92×，`layers` 对上下文呈 `0.0215 ms/行` 线性开销 + ~7 ms launch 税，且 `--batch 0 --no-graphs` 互斥），且最新上游 `df2c3ff30` 已自带原生 CUDA/HIP/Metal `dflash2_poly.cu`。已彻底从本分支删除旧 L2 `dflash2` 实现与残留 CMake 引用。
3. **`.71` 废弃全量移植（`cuda_compat/`、`tq_runtime.hpp`、`leapquant-v3/include/leapquant/gdn_state_codec.hpp` 孤立头文件）**：K-084 审计已证实其存在 HIP 自包含与错误 warp 掩码、头文件无实现等问题；本分支不合入。
4. **`.71` `tools/qwen4_tokenizer.py`**：上游 `df2c3ff30` 的 `terminal/tools/strata_tokenizer.py` 已原生支持 `qwen4`（`QWEN35_PATTERN` + `ignore_merges=True`）及多 33 CONTROL token，无需重复维护独立副本。
5. **`.50` 历次未过门实验（仅记逻辑，未保留代码）**：
   - **K-099 Multi-Q Hachi scan**（`hachi_attention.hip`）：共享 factor 核在多行下 5.51→8.27 ms/rd 不达标；保留的仅是 `hachi_attention_test.cpp` 的 `--check-hachi-cohort` 独立测试夹具（作为正常回归守护，无生产代码改动）。
   - **K-111/K-115 v3 refill pacing & 粗糙点积 prefill**：造成活跃槽饥饿与 4K top-1 跌落（16/17），已撤回。
   - **K-124 64-thread IQ3 down CTA**：ABBA 负余量 `-72.89 / -29.52 µs`，不进入生产核。
   - **K-125 6-row 投机预算上限**：反事实回放对 Warm B8 呈净负（accepted bonus 下降）。
   - **K-129 `.184` 跨槽共享 copy（`HERD_INKLING_SHARED_COPY=1`）**：6 行共享验证需独立 128×8 缓冲 + host-assisted 路由，短双序仅 `1.001×~1.007×` 未达净收益门槛，未合入，保持默认普通 BGEN。
   - **K-130/K-133 8-worker 默认切换**：缺乏同档直接 `n=4` 证据，保持默认 4 workers 不变。

## 4. 本轮实际验证（统一代码树 + 最新上游 `df2c3ff30`）

| 检查项 | 环境 / 目标 | 结果 |
|---|---|---|
| `third_party/upstream` 状态 | `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3` | `git status --porcelain` 空，零改上游 |
| `tools/verify_modules.py`（裸仓） | 全模块清查 | **21/21 PASS** |
| `tools/verify_modules.py --build-dir build/cuda-sm86` | `cuda-sm86` 构建合约 | **21/21 PASS** |
| `tools/verify_modules.py --build-dir build/cuda-sm75-qwen4 --expected-cuda-arch 75` | `cuda-sm75-qwen4` 构建合约 | **21/21 PASS** |
| `cmake --preset cuda-sm86` 全栈编译 | `strata-poly` + 全部 `herd-*` 测试（含全 10 CUDA 模块） | 编译链接全部通过 |
| `cmake --preset cuda-sm75-qwen4` 编译 | `strata`（`q4_lite`）+ `qwen4-sm75-routed` | 编译链接通过，`HERD_MODULES=qwen4-sm75-routed` 安装 2 条 seam，`none` 为 0 |
| `ctest --test-dir build/cuda-sm86 -R '^herd\.'` | GPU+CPU 单元/契约回归（含修复 `parity.hip` `guard_floats` 越界后重跑） | **136/136 PASS**（不含需模型环境变量的 `bgen`/`inkling_bgen`） |
| `HERD_BATCH_COPY_INK_MODEL=... inkling_bgen_test.py` | 真实 Inkling-2-Mini GGUF `--batch 2` | PASS（bit-exact + accepted>0） |
| 协同实机验证（Inkling-2-Mini `BCO+BGEN` 2×32 tok） | 9 模块同装同开（`resident-trim,stable-checkpoint,yarn-rope,leapquant-v3,grouped-moe,dspark-q4km,inkling-expert-handoff,inkling-q8-kv,batch-copy-draft`） | `HERD_MODULES=none`（fp16）与 9 模块全开（q8_0）**2×32 token 逐位一致**，且 `batch-copy-draft`（16 次 active=2 offered=3 accepted=3）、`grouped-moe`、`inkling-q8-kv`（48-visit mask `e3d00000`）、`inkling-expert-handoff`（decode 864/batch 768）全部真实命中协同工作 |
| 协同实机验证（单流 DSpark Q4_K_M + TurboQuant `saw4k4v`） | `dspark-q4km`（`HERD_DSPARK_PARTIAL=1`）+ `turboquant-kv`（`HERD_TQ_KV=saw4k4v`）+其余模块 | 均完整生成 16 token 正常退出，`HERD_SEAM_TRACE` 实证各模块真实命中；`inkling-q8-kv` 与 `turboquant-kv` 互斥组合 fail-closed 退出 134 |
| `tools/test_qwen4_pack.py` / `polystrata_baseline_test.py` / `bench_modules_test.py` | CPU Python 测试 | 5/5（1 skip 无真实 shard1）、4/4、8/8 全部通过 |

### D. 本轮交叉移植实测（cuda-sm86，Qwen4-35B-A3B / LFM2.5-8B-A1B，真机 RTX 3070 Ti）
- **单流 CLI `--tokens … --max-new 16`（Qwen4，220-token prompt 强制 prefill 路径）**：`none` vs `turboquant-kv`（turbo3v/turbo4k3v/saw4k4v，`--kv q8_0`）**16/16 逐位一致**；`none` vs `leapquant-v3`（`HERD_LEAP=1`，Qwen4 sigmoid compact 生效）**16/16 逐位一致**；`leapquant-v3` 未设 `HERD_LEAP` 时 0 seam（上游 GDN 原样）与 `none` 一致。
- **TurboQuant 门控 fail-closed**：`HERD_TQ_KV` 未设/`none` 与 `none` 一致；非法值 `bogus` 在 preflight `abort`（rc=-6）；`--kv q4_0` 回原路径与 `none` 一致；LFM2（`head_dim=64` ≠128）`HERD_TQ_KV=turbo4k3v + --kv q8_0` 与同格式 `none`（`--kv q8_0`）逐位一致，属已声明 no-op（注意：默认 fp16 的 none 输出与 q8_0 不同，此为格式差异非模块分叉）。
- **Qwen4 serve BGEN 2×8（`--no-graphs`）**：`none` vs `batch-copy-draft` 双槽逐位一致；但因仅 2221/10496 专家驻留（`all_cached()==false`），cohort 未命中、零 trace——parity 通过、加速未验证，需大显存复验。
- **LFM2 serve BGEN 2×8（`--no-graphs`，704/704 专家全驻留）**：`batch-copy-draft` cohort 真实命中——6 条 trace 中第 3 条 `proposed=6 offered=2 accepted=2 pairs=2`、第 4 条 `rewound=2`（通用路径快照+回滚工作）；双槽输出与 `none` 逐位一致。即 LFM2 batch-copy 交叉移植已在小显存机器上实测命中，仅 Qwen4 因 35B 规模受显存限制待复验。
- **LFM2 grouped-moe parity（`--kv q8_0` 与 fp16 两种格式各 8 token）**：`none` vs `grouped-moe` 逐位一致——`moe_card` 准入扩展在 LFM2 上行为正确（CUDA IdsGroups ABI 内部命中）。注意 fp16 与 q8_0 两种格式间 token 不同，属量化差异非模块分叉。
- **单元回归**：`ctest -R 'leapquant|grouped_moe|turbo|cuda_'` **51/51 PASS**（含新增 sigmoid 门测试）；`verify_modules.py` 裸仓与 `--build-dir build/cuda-sm86` 均 **21/21 PASS**；上游零修改。
- **交叉移植适用性总账（8 架构 × 18 模块，结论已落地）**：
  - 已移植生效：`grouped-moe`、`batch-copy-draft`（generic cohort）、`leapquant-v3`（sigmoid 门）、`turboquant-kv`（Qwen4 dense / LFM2 h128 门控）、`yarn-rope`、`resident-trim`、`stable-checkpoint`（架构无关/已验证），共 7 项跨 Qwen35/Inkling2/Qwen4/LFM2 至少两架构实测。
  - **ROCm RX 6800 复验（`.50`，2026-12-05，交叉移植合并后）**：SAGE 原生 turboquant-kv(`turbo4k3v`)/leapquant-v3/grouped-moe/batch-copy 各 8 token 全部与 none 逐位一致且 batch-copy cohort `proposed/offered/accepted` 非零命中；LFM2 同栈（grouped+resident+stable+yarn+leap+batch-copy）8 token 逐位一致并命中 `2 of 2 guessed tokens right`；LFM2 + `full`（含 turboquant）按设计 fail-closed `turboquant-kv supports only the qwen35moe architecture`（HIP 上 Qwen4/LFM2 gate 为 CUDA-only，拒绝优于静默半压缩）。
  - **三机同步（2026-12-05）**：本机/`.50`/`.71` 均同步至 `wip/2026-12-05` `0165341`；`.50` `wip-sage` 构建 EXIT=0、21/21 verify；`.71` `cuda-sm75-qwen4` 构建 EXIT=0、21/21 verify，pack 生成 `decode 39.5 tok/s`、输出 `6 24218 10 4838 1665 15 16 17` 证明 sm75 qwen4-sm75-routed 与新交叉移植共存。
  - 刻意架构限定（不算缺口）：`inkling-expert-handoff`、`inkling-q8-kv`、`dspark-q4km`、`vision-q4km` 硬绑 Inkling2 几何或 DSpark 词表；`qwen4-sm75-routed` 硬绑 sm75 `q4_lite` pack；`kv-p1-trace` 为 HIP 诊断。这些不适合也无意义交叉移植。
  - 理论可移植但当前无本地验证模型、按纪律不空写代码：Glm5Next 的 KDA 是 `state_` 内 gated-delta（sigmoid 输出门 + 独立 decay 结构），与 Qwen4 GDN 同族但 decay/conv 布局不同；若日后引入 GLM 模型，leapquant sigmoid 门可泛化至 KDA，需先实测确认数学等价后再接 seam。其余架构（DeepSeek4 DSA indexer / Flint / Kolibri1 / Laguna / Gemma4）全为纯 attention（`recurrent_floats==0`），无 GDN 状态可压缩，LeapQuant 不适用。


## 5. 三机统一分支《西游记》（`pg23962.txt`）实机验证总表（2026-12-05，`wip/2026-12-05` + `df2c3ff30`）

三台机器全部拉齐至同一分支 `wip/2026-12-05`（HEAD `259c024`）及同一上游 `df2c3ff30`，各自独立编译对应产品二进制并实测真实《西游记》文本生成（所有 GPU 均在结束后回归空闲基线）。

### A. 本机 `.184`（RTX 3070 Ti `sm_86` · `Inkling-2-Mini-IQ2_S` · `build/cuda-sm86/upstream/strata-poly`）
- **单流 512 prompt → 128 tok（`--batch 0 --vram-reserve-mib 1536`）**：
  - `none`（`fp16`）：prefill `885.5 ms`（`578.2 tok/s`），decode **`65.63 tok/s`**（`1950.2 ms`）。
  - `DSpark Q4_K_M`（`HERD_DSPARK_PARTIAL=1`）+ `inkling-expert-handoff` + `grouped-moe` + `resident-trim` + `stable-checkpoint` + `yarn-rope`：prefill `858.5 ms`（`596.4 tok/s`），decode **`91.49 tok/s`**（**`1.394×`**，`drafts=63/76`；21/128 后发散）。
  - `turboquant-kv`（`saw4k4v`）+ 其余模块（`--kv q8_0`）：prefill `882.5 ms`（`580.2 tok/s`），decode **`68.60 tok/s`**（**`1.045×`**，前 82/128 一致）。
- **双并发 `BCO+BGEN` 2×1024 prompt → 2×128 tok（`--batch 2 --window 4 --lookup 3`）**：
  - `none`（`fp16`）：`bt_tok/s=63.72`、`e2e=48.81`（`slot0` `3986.1 ms`、`slot1` `2987.0 ms`）。
  - **9 模块全开**（`resident-trim,stable-checkpoint,yarn-rope,leapquant-v3,grouped-moe,dspark-q4km,inkling-expert-handoff,inkling-q8-kv,batch-copy-draft`，`53 seams`）：`bt_tok/s=66.65`（**`1.046×`**）、`e2e=50.94`；`slot0` 与 `none` **128/128 逐位一致**（`slot1` `19/128`，因 `inkling-q8-kv` 量化近似误差正常分叉）；`grouped-moe`、`inkling-expert-handoff`（`decode=4088`、`batch=3198`）、`batch-copy-draft`（`95` 轮）全部真实命中。

### B. `.50`（RX 6800 `gfx1030` · `SAGE-A1P5` · `build/wip-sage/upstream/strata-poly`）
- **静态与回归门禁**：`tools/verify_modules.py` **21/21 PASS**；`ctest` 定向 **13/13 PASS**（含 `saw4_codec`、`hachi_attention`、`vmm_kv_plane`、`leapquant_gdn_gpu`、`grouped_moe{,_decode,_prefill}`、`batch_copy_draft_{policy,history}`、`core` 4 项）；58 条 seam 全部成功解析。
- **短文 `512` prompt（`--batch 2 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`）**：
  - 单流 `GEN 128`：`none` **`80.68 tok/s`**（pp `666.3 ms`）vs 全栈（`all4 + batch-copy-draft + grouped-moe + trim/ckpt/yarn`，`HERD_TQ_KV=saw4k4v`）**`92.75 tok/s`**（**`+14.96%`**，pp `618.8 ms`；前 20/128 一致）。
  - 双并发 `BCO+BGEN` `2×128`：`none` **`53.09 tok/s`**（`4.784 s`）vs 全栈 **`175.28 tok/s`**（**`+230.14%`**，`1.449 s`，受《西游记》重复句式高 copy 命中驱动；前 16/128 一致）。
- **16K Pure `16353` prompt → 128 tok（`--batch 0 --lookup 0 --no-draft`）**：
  - `none`：prefill **`11.47 s`**（`1426.3 tok/s`），decode **`61.90 tok/s`**（`2067.9 ms`）。
  - 全栈（`all4 + grouped-moe + trim/ckpt/yarn`，`saw4k4v`）：prefill **`7.49 s`**（`2183.6 tok/s`，**`1.531×`**），decode **`72.66 tok/s`**（**`1.174×`**；前 4/128 一致；`leapquant-v3` 节省 `23.83 MiB`/copy）。

### C. `.71`（RTX 2080 Ti `sm_75` · `Qwen4-35B-A3B` `pack-q4lite` · `build/cuda-sm75-qwen4/upstream/strata`）
- **静态与构建门禁**：`tools/verify_modules.py --build-dir build/cuda-sm75-qwen4 --expected-cuda-arch 75` **21/21 PASS**；`qwen4-sm75-routed` 安装 2 条 seam，`none` 为 0。
- **硬件前置处置记要**：当前 boot（`bc8f8276`）中故障卡 `0000:03:00.0`（缺供电、`RmInitAdapter failed -EIO`）仍绑定在 `nvidia` 驱动上导致任意用户进程 `cuInit` 返回 `101 (invalid device ordinal)`；在对该死卡执行 `printf "0000:03:00.0" > /sys/bus/pci/drivers/nvidia/unbind`（不影响 `04:00.0` 显示卡）后，健康卡 `0000:02:00.0`（`200 W`）正常枚举（`cudaGetDeviceCount=1`）。**注意：若 `.71` 再次重启，需物理拔除 `03:00.0` 或在启动后重新 unbind 该死卡**。
- **`512` prompt 实测（单卡 `02:00.0`，`--max-context 1024 --spec 2 --prefill 32 --batch 2`）**：
  - 单流 `GEN 128`：`none` TTFT `9221.0 ms` / decode **`61.56 tok/s`** vs `qwen4-sm75-routed`（`mode-8 hits=240`）TTFT `7723.1 ms` / decode **`68.00 tok/s`**（**`+10.46%`**，`128/128` 文本输出一致，均为有效中文《西游记》续写）。
  - 双并发 `BGEN 2×128`：`none` **`25.86 tok/s`**（`9.823 s`）vs `qwen4-sm75-routed` **`27.14 tok/s`**（**`+4.97%`**，`9.358 s`，`slot0` 与 `slot1` 均 **`128/128` 逐位一致**）。

