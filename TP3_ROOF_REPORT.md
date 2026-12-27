# TP3 双流 Prefill 与 Decode：冻结工作模型与实测达成率（`.71`）

> 更新：2026-12-23
> 测试对象：`Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`，双流（`B=2`）《西游记评书》（`b2_long_2016`），**TP3**（`--layer-split 14,27`）  
> **[修复后同版五轴 11111](#tp3-final) 通过两项冻结工作模型验收。** 三卡同步正文 Prefill **760.268 ms/请求（83.60%）**，双槽 R4 Verify **8.962 ms/拍（83.55%）**。含草稿、提交的 R4 整拍 10.086 ms；每槽 512 token，按各自全部 511 个间隔为 **120.00 / 143.86 tok/s**。两臂各 1357 行全词表 logits 与正确联合参照逐位一致。
> **实测是双槽合批 TP3，不是跨槽 Tik-Tok 或全 P2P。** 从最早首词到最晚末词共 **234.51 tok/s**。真实四行平均每层只用到 **17.54** 个不同专家，不是独立均匀假设的 30.53 个。[§5.77 同型归约与实测路由](#tp3-route-calibration)显示，独立估算会跨过 80% 判定线；没有足够证据确认两项都达到真实物理可达上界的 80%。
> 比例按[§5.69 事先冻结的算式](#tp3-frozen)计算，不是完整 Decode 或真实物理最优的达成率。[§5.72 三卡标定](#tp3-bus)与[§5.73 链路约束](#tp3-link)给出可复算的物理依据及局限。旧漏归约成绩与 Prefill 80.50% 已撤回（§5.54）；[四轴 1111](#tp3-06308c29) 的 Verify 仅 79.35%，[五轴旧启动](#tp3-qsa-pair) 的 8.930 ms 因后续质量批次中止而只作历史单项，均不参与本次联合验收。
> §3 至 §5.53 是历史实验记录。文中“正式栈”“晋升”“0-ULP”只说明当时配置、局部算术或与旧参照的比较，不能证明完整 TP3 推理正确。§5.53 的 P2P 初始化成功不代表逐行通信改道。

## 1. `.71` 实测硬件参数

- **内核**：`7.0.14-navi21-x99-highbar-dma-limit`
- **GPU**：3 × AMD Radeon RX 6800（`0x73bf`, `gfx1030`, 理论峰值 `512 GB/s`/卡）
- **出厂功耗墙（sysfs `power1_cap`）**：
  - `GPU0` (`card1`/`hwmon2`)：`227W`（default `227W`, max `249W`, min `208W`）
  - `GPU1` (`card2`/`hwmon3`)：`203W`（default `203W`, max `223W`, min `186W`）
  - `GPU2` (`card3`/`hwmon4`)：`215W`（default `215W`, max `236W`, min `197W`）
- **实测单卡 D2D 显存带宽（256 MiB, 20 iters, `/home/kunweiz/tp3_p2p_bench/d2d_bw`）**：
  - `GPU0`：`435.08 GB/s`（`1.234 ms/iter`）
  - `GPU1`：`434.46 GB/s`（`1.236 ms/iter`）
  - `GPU2`：`435.01 GB/s`（`1.234 ms/iter`）
  - 三个单卡速率之和：`1,304.55 GB/s`（理论峰值之和的 `84.9%`），不是三卡同步墙钟吞吐，后者见 §5.72。
- **实测 P2P 互联带宽（`UNCACHED_VRAM`, `bad=0`, 4 MiB, 15 CTAs, `p2p_bw_test`）**：
  - `0->1` / `1->0`：`4.63` / `4.61 GB/s`（`0.906` / `0.911 ms`）
  - `0->2` / `1->2`：`5.41` / `5.41 GB/s`（`0.776` / `0.776 ms`）
  - `2->0` / `2->1`：`4.65` / `4.64 GB/s`（`0.902` / `0.904 ms`）
  - `p2p_ar_bench`（旧 cached-flag 微基准）：`flag` 使用普通 `hipMalloc` 分配导致 6 个方向均 `2000 ms` 超时；改用 `hipExtMallocWithFlags(..., hipDeviceMallocUncached)` 或 `hipHostMallocCoherent` 后实测可通且 `bad=0`（`p2p_bw_test` `4.61–5.41 GB/s`，`p2p_ar_diag` `uncached_interleaved`/`uncached_split_pa_pb`/`cached_data_vol_ld` 三组均 `tout=0 bad=0`）。主路径暂保持 `p2p=0` 系因全路径 uncached 迁移与 KL/稳定性尚未闭环，而非硬件不可通。

## 2. 冻结的工作模型与验收门限（物理上界证据尚不完整）

原始算式与硬件标定见 [§5.69](#tp3-frozen)。比值是模型时间除以实测时间，不是硬件利用率。

### 2.1 Prefill（按提示长度线性外推）

- PP2016 线性估算：`322.855 ms × 2016 / 1024 = 635.62078125 ms ≈ 635.62 ms`。
- **80% 冻结门限**：**`<= 794.53 ms`**。按舍入后的时间限值判定；展示比例另用 `635.62 ms` 除以实际用时，边界处存在舍入差。
- `sb2_exp_rot`（`HERD_ROCM_TP3_SHARED_BAL=2 + HERD_ROCM_TP3_EXP_ROT=1`）post-boot 同轮实测：
  - 6 份请求只剔除第 1 份，余下 5 份的主机提交时间为 `[789.294, 790.304, 788.543, 789.641, 790.341] ms`，均值 `789.6246 ms`；不含后续同步，不能用于验收。
  - 同批 rank 0 GPU 事件均值 `795.3082 ms` 也不是三卡完成墙钟。修复后同步计时见 §5.68。

### 2.2 Decode（历史 AR 微基准与假设情景）

- 单流 `B=1`（`--no-draft --follow`，128 tok）权重读取时间估算（活跃参数约 `3B`, `UD-Q4_K_XL`, 单卡实测 D2D 有效带宽 `434.85 GB/s`）：
  - `~0.65 GB / 434.85 GB/s ≈ 1.49 ms/tok`
- 每 token 80 次 AR（40 层 × 2）按不同微基准估算，假设不与读取重叠（`sb2_exp_rot` 实测 `132.52 tok/s` = `7.546 ms/tok`，高于 `ctrl_18` 的 `131.33 tok/s` 达 `+0.91%`）：
  - **1-row fp16 实测（`20.45 µs/AR`，#1125；`19.985 µs/AR`，#1135）**：`80 × 20.45 µs = 1.636 ms` → `roof ≈ 1.49 + 1.64 = 3.13 ms/tok`（`319.5 tok/s`）→ 达成率 **`41.5%`**
  - **1-row i8g256 实测（`13.676 µs/AR`，#1135）**：`80 × 13.676 µs = 1.094 ms` → `roof ≈ 1.49 + 1.09 = 2.58 ms/tok`（`387.6 tok/s`）→ 达成率 **`34.2%`**
  - **2-row fp16 实测（`38.37 µs/AR`，#1125；`37.566 µs/AR`，#1135）**：`80 × 38.37 µs = 3.070 ms` → `roof ≈ 1.49 + 3.07 = 4.56 ms/tok`（`219.3 tok/s`）→ 达成率 **`60.4%`**
- **双流 `B=2` MTP verify（每槽 anchor 与 guess 各一行，共 4 个验证行，非 4 个输出 token）历史口径（#1129/#1135）**：
  - `vram_floor_ms = 4.412 ms`（`约 1.945 GB/rank ÷ Triad 440.81 GB/s`），实测 `verify_ms = 12.594 ms`（`beat_ms = 13.855 ms`）：
    - `optimistic`（`38.45 µs/AR` → `3.076 ms`, `roof = 7.488 ms`）：按展示值 **`59.46%`**，按未舍入的 `7.4875733 ms` 为 `59.45%`。
    - `1-CTA 4-row fp16`：拟合 `74.21 µs × 80 = 5.9368 ms`，加未舍入访存项后约为 `10.348 ms`；实测 `73.859 µs × 80 = 5.90872 ms`。两者不混用，均不替代 `7.488 ms` 工作模型。
    - `2-row × 2`（`2 × 38.37 µs` → `6.139 ms`, `roof = 10.551 ms`）：达成率 **`83.78%`**
  - 注：multi-CTA 4-row fp16 微基准（#1135）实测 `31.2 µs/AR`，显著低于 1-CTA `73.86 µs/AR`；因此 `B=1` Decode 与 `B=2` verify 均不应再用无实测依据的 `~60 µs/AR` 声称 `83.3%`。
  - **实测 `[verify-prof]` 无阻塞双缓冲剖析（`sb2_exp_rot`, `.71:/tmp/verify_prof_sb2_exp4.json.stderr`, `exit code 0`, `r1 wall=2265.53ms`）**：修复 `hipEventQuery` 污染 `hipGetLastError()` 后成功采集到 `beat=1 rows=4 n_attn=0 n_moe=40 attn_ar_ms=0.000 moe_ar_ms=1.246 gap_attn_ms=0.000 gap_moe_ms=258.481 total_ms=259.728`。其中 40 次 4-row MoE AR 累计仅 **`1.246 ms`**（均值 **`31.15 µs/AR`**），与 `#1135` `multi-CTA 4-row fp16` 微基准（`31.2 µs/AR`）精确吻合（注：`n_attn=0` 表明 `rows=4` attention AR 走未插桩路径，`gap_moe_ms` 跨多拍含计算与调度间隔）。
  - **实测 `[verify-prof]` attention AR + 全拍总耗时剖析（`sb2_exp_rot`, `.71:/tmp/verify_prof_sb2_exp6.json.stderr`, `r1 wall=2315.35ms`）**：对 fallback `sym_tp3_allreduce_inplace_fmt`（`rows <= kSymTp3MaxRows`）插桩并添加 `hipStreamIsCapturing` 保护后，测得完整 40 层 attention AR 与单拍总耗时：
    - `rows=4`（`B=2` active, 稳态 `n=19`, `beat=1..19`）：`n_attn=40`, `attn_ar_ms` 均值 **`0.955 ms`**（**`23.88 µs/AR`**），`total_ms` 均值 **`11.506 ms`**，`gap_attn_ms` 均值 `10.285 ms`（含 40 层 MoE 计算、MoE AR 及 norm/router）。
    - `rows=2`（`B=1` tail, `n=1`, `beat=21`）：`n_attn=40`, `attn_ar_ms = 0.727 ms`（**`18.18 µs/AR`**），`total_ms = 8.803 ms`，`gap_attn_ms = 7.869 ms`。
    - `vprof4` 的 `n_moe=40` 跨多拍，不能与 `vprof6` 的单拍时间相加。`vprof6` 每拍只记录 `n_attn=40, n_moe=2`。§5.54 的三卡 trace 与源码表明，28 开关 U8 路径缺少的 38 次 MoE AR 并非仅仅漏记。
- 双流 `B=2` 含 MTP 实测（`dec128`, post-boot）：
  - 第 2 轮两槽各 127 个生成间隔，分别耗时 `1913.13/997.14 ms`，约 `66.38/127.36 tok/s/slot`。从首槽首 token 到两槽末 token 共 `254` 个间隔，约 `132.77 tok/s`（含第二槽预填充），不能把后槽速度翻倍。

## 3. Post-Boot 同轮基准矩阵与 KL 汇总

> 下表 `pp_net` 和百分比均为旧提交时间口径，非同步完成时间；`kl_sh` 为旧 top-32 近似，不参与正式全词表门。

| 配置 | 稳态 `pp_net_mean` | `pp_net_median` | 相对 `794.53 ms` | 线性达成率 | Fair `kl_sh_mean` | `kl_sh_max` | `kl_un_mean` | `tvd_mean` | `top1` | Pure Decode (`--no-draft`) |
|---|---|---|---|---|---|---|---|---|---|---|
| `ctrl_18` (`256/256/0`) | `796.596 ms` | `796.347 ms` | `+2.07 ms` | `79.79%` | ref | ref | ref | ref | ref | `131.33 tok/s` |
| `pb2048` (官方单 chunk) | — (pre-boot `799.542 ms`) | — | — | — | `0.02447` | `0.08766` | `0.02829` | `0.06255` | `0.9062` | — |
| `exp_rot_only` (`256/256/0 + EXP_ROT=1`) | `792.934 ms` | `793.512 ms` | `-1.60 ms` | `80.16%` | `0.02456` | `0.07094` | `0.02783` | `0.06235` | `0.9375` | `132.28 tok/s` (`+0.72%`) |
| `sb2` (`256/0/256`) | `795.852 ms` | `795.220 ms` | `+1.32 ms` | `79.87%` | `0.02690` | `0.15187` | `0.02994` | `0.06418` | `0.9375` | `132.37 tok/s` (`+0.79%`) |
| `sb2_exp_rot` (`256/0/256 + EXP_ROT=1`) | `789.625 ms` | `789.641 ms` | `-4.91 ms` | `80.50%` | `0.03070` | `0.15787` | `0.03423` | `0.06653` | `1.0` | `132.52 tok/s` (`+0.91%`) |
| `sb1` (`0/0/512`) | `786.628 ms` | `786.693 ms` | `-7.90 ms` | `80.80%` | `0.04590` | `0.16585` | `0.05408` | `0.08880` | `0.9062` | — |

## 4. KL 归因与已证伪负结论

- **512 列单 amax 量化 bug 已定位**：`sb1` (`0/0/512`) 的 `sh_bal_noskip`、`sh_bal_nostream`、`00512_shexp_fused0` 三者 KL 完全相同（`kl_sh_mean=0.04590, top1=0.9062`）。改为 `256/0/256` 后 `kl_sh_mean` 骤降至 `0.02690`（`-41.4%`），证实 512 列单 amax/量化是 `0/0/512` 额外 KL 恶化的主因。
- **全词表 logits 确定性与逐层分叉定位（`.71:/tmp/kl_full_check/`）**：
  - `ctrl_a` vs `ctrl_b`（同配置复跑，`HERD_TP3_DUMP_LOGITS_PATH`，`vocab=248320, rows=4`）逐位 `0-ULP` 一致（`max_abs=0.0, mean_abs=0.0, full_kl=0.0`），彻底排除非确定性噪声。
  - 全词表漂移：`sb2` vs `ctrl_a` `row=0` `max_abs=1.79709 / mean_abs=0.26525 / full_kl=0.028451`（`row=3` `full_kl=0.073964`）；`exp_rot` vs `ctrl_a` `row=0` `max_abs=1.70191 / mean_abs=0.296688 / full_kl=0.02524`（`row=3` `full_kl=0.091831`）；两者 4/4 `top1` 一致。
  - 逐层探针（`HERD_ROCM_TP3_LOG_LAYER_HASH=1`，`pf_moe_ar` `gr_xn`，`layer_probe.json`）：
    - `exp_rot`：`L0` 仅 `dl2=+0.000013 / dsum=-0.000852`（`1e-5` 级），`L1` 仍为 `1e-5` 级，**`L2` 跳升 ~100×**（`dl2=-0.001416 / dsum=-0.194349`），chunk 1 `L30` 放大至 `dl2=-0.465236 / dsum=+15.280357`。
    - `sb2`（`256/0/256`）：**`L0` 即分叉**（`dl2=-0.000515 / dsum=+0.041867`，约为 `exp_rot` 的 **40×**，系移动 100% 激活的 `shared_off=256` 改变了 `rank1`/`rank2` 的 pre-AR FP16 局部和），`L1` `dl2=+0.001839`，`L5` `dsum=+2.146934`，chunk 1 `L30` 达到 `dl2=+0.106287 / dsum=-16.530082`。
  - 证据边界与待验假设：未见 `run_shared`/`sh_off`/`sh_ff` 硬编码 rank 索引 Bug。进一步通过 `HERD_ROCM_TP3_DEBUG_AR_FP32=1`（3-rank 全量 40 层，`.71:/tmp/dbg_ar_fp32_{ctrl,sb2,exp}.json.stderr`，已拉回本地 `/tmp/`；源码 `musa_sym_tp3.hip:5358-5408` 确认 `sum32` 累加 `fo_inout` shared 输出与全部 routed experts）得到：
    - 三组在全部 40 层上的单卡 FP16 预 AR 截断相对误差 `rel_l2` 均稳定在 `2.0e-4 ~ 2.18e-4`。
    - **L0 分叉**：`exp_rot` 的 3-rank 合并活跃专家集合与槽位顺序同 `ctrl` 完全一致，三卡 `sum32` 合计精确相等（`-0.285956` vs `-0.285956`）；而 `sb2`（`256/0/256`）在 L0 的三卡 `sum32` 合计已偏离 **`-0.016463`**（`-0.302419` vs `-0.285956`，约为 FP16 截断噪声 `~1e-4` 的 160 倍以上），且未改 routed/shared 的 `rank=0` 也出现 `sum32` 变化（`+0.155816 → +0.134443`）与 `115 ↔ 50` 槽位互换（slot 3/4）。
    - **L5 / L30 路由检查（合并 3-rank active `ids` 集合）**：L5 上 `ctrl` 与 `sb2` 均为 `{58, 77, 117, 159, 167, 186, 233, 247}`，`exp_rot` 首次出现 routing flip（`117 → 154`）；L30 上三组 3-rank 合并活跃集合完全一致（`{10, 22, 44, 95, 114, 123, 241, 247}`，无 flip），但三卡 `sum32` 合计已漂移至 `ctrl=-0.571409`、`sb2=-0.381955`、`exp=-0.455098`。
    - **40 层 `sum32` 演化分离**：`exp_rot` 在 L0 与 L1 的三卡 `sum32` 误差均精确为 **`+0.000000`**，仅在 L2 首次出现 `-0.007024` 偏差，L33 放大至 `+0.928309`（纯 FP16 AR 归约次序放大特征）；`sb2` 则在 L0 直接偏离 `-0.016463`、L1 偏离 `+0.037930`、L33 偏离 `+0.953760`。已排除 `seams.cpp` 中 `is_shexp`/`n_ff_shexp_` 误伤 `is_router` 的路径（26 处均限定在共享专家装载与分支，`is_router` 排除 `_shexp`）。
    - 进度：`rows=4` `attn_ar` 插桩及 `hipStreamIsCapturing` 保护已完成（见 §2.2 `vprof6`）；下一步聚焦 `sb2` L0 `rank=0` 槽位互换排查、FP32 pre-AR AllReduce 因果对照实验，以及 `B=2` verify 中约 `9.31 ms` 非 AR 开销拆解。
- **已证伪负结论**：
  - `HERD_ROCM_TP3_SHARED_STREAM=0`：`+18.66 ms` Prefill 回退（`823.066 ms`）。
  - `HERD_ROCM_GDN_PF_COLS=16`：`804.321 ms`（无收益）。
  - `HERD_ROCM_GR_PF_SKIP_DEAD_GR_LO=1`：`804.986` vs `804.738 ms`（无收益）。
  - `C1+P0+P1` on `0/0/512`：`+0.59 ms` 回退。
  - `sh_ff=128`（`128/128/256`）：受限于 `kImmaGroupK=256`。

## 5. 产物路径

- `.71:/home/kunweiz/tp3_p2p_bench/postboot_matrix_summary.json`
- `.71:/home/kunweiz/tp3_p2p_bench/pure_decode_fair.json`
- `.71:/home/kunweiz/tp3_p2p_bench/kl_sh_bal_256_0_256.json`
- `.71:/home/kunweiz/tp3_p2p_bench/kl_sb2_exp_rot.json`
- `.71:/home/kunweiz/tp3_p2p_bench/bak_sh_bal2/musa_sym_tp3.hpp`
- `.71:/home/kunweiz/tp3_p2p_bench/d2d_bw.cpp`

## 5. 历史实验与勘误（以 §5.54 的验收边界为准）

### 5.1 HIP Graph 捕获命中率与净收益
- 在 `seams.cpp:7918-7963`（`sym_tp2_capture_graph_only`）与 `19362-19371` 植入诊断日志后，于 `.71` 运行 `sb2_exp_rot`（`b2_long_2016`，`--max-new 32 --rounds 1`，`HERD_ROCM_SYM_TP3_GRAPH=1`）：3 张卡全部输出 `capture-ok`（共 12 次，涵盖 `wkey_sz=7, 171, 5, 87`），**零 `fail-*`、零 `fallback-trio`**。
- **公平无 `vprof` 同口径对比（`HERD_MUSA_BGEN_PROF=1`）**：`GRAPH=1`（`.71:/tmp/bgen_prof_sb2_exp_graph1.json.stderr`）`beats=23 avg_beat_ms=13.046 draft_ms=0.858 verify_ms=11.893 commit_ms=0.295 accept=18/43 (41.9%)`；`GRAPH=0`（`.71:/tmp/bgen_prof_sb2_exp_graph0.json.stderr`）`B=2` `beats=20 avg_beat_ms=13.115 draft_ms=0.838 verify_ms=11.976 commit_ms=0.300 accept=17/40 (42.5%)`（`B=1` tail 2 拍 `verify_ms=9.094`）。两臂差值为 `avg_beat -0.069 ms` / `verify -0.083 ms`。
- **带 `vprof` 诊断运行（受 `vprof` 不对称开销混杂，不作为净收益结论）**：`vprof_graph_diag`（`GRAPH=1`）因 `hipStreamIsCapturing` 守卫使 `begin` 返回 `-1` 且回放不经 CPU 钩子，打印 `0` 条 `verify-prof`，得 `verify_ms=11.746`（`avg_beat_ms=12.920`，`accept=18/43`）；`vprof_nograph_diag`（`GRAPH=0`）打印 `22` 条 `verify-prof`，得 `B=2 verify_ms=12.178`（`avg_beat_ms=13.317`，`accept=17/40`）。两臂相差 `-0.43 ms/verify` 混杂了 `vprof` 开销，**待同口径复测**。
- **输出一致性风险**：多轮重复中 `GRAPH=1` 与 `GRAPH=0` 的 `accept` 恒为 `18/43 (41.9%)` vs `17/40 (42.5%)`（beats 23 vs 20+2），提示 Graph 路径可能改变了输出或尾拍调度（**已于 §5.5 定位为 `begin_step`/`prepare_ple` 被 replay 跳过并修复，实锤 `TOKS_EXACT_EQUAL=True`**）。

### 5.2 `rows=4` Verify 分支锁定与非 AR 瓶颈
- 在 `musa_sym_tp3.hip:4954` 为 `sym_tp3_allreduce_inplace_fmt` 增加 `vprof_kind`（`attn=1`、`line 6392` `moe=2`）并确认 `gr_write`（`5760`）与 `gr_prep`（`5820`）均已埋 `kind=2`、`SymTp3VerifyProf::kSlots = 80`（无截断）、`musa_sym_tp3.hip:6253` 为 `m > kSymTp3MaxRows` 后，稳态 `beat=1..19` 仍为 `n_attn=40 n_moe=2`（`attn_ar_ms` `0.875-1.043 ms`、均值约 `0.955 ms`；`moe_ar_ms` `0.040-0.082 ms`；`total_ms` `11.358-11.592 ms`）。
- 在 `seams.cpp:4280-4293` 对 `rows==4, rank==0` 统计首 3 拍（`.71:/tmp/lock_moe_br.json.stderr`）：`beat=0/1/2` 全部稳定为 `down_combined=0 moe_sum_later=40 tp3_eng_mc=0`，确认 **40/40 层全部进入 `e->moe_sum_later(rows)` 延迟合并**。
- `beat=1` 四段计时之和 `0.889 + 0.044 + 10.301 + 0.220 = 11.454 ms` 与 `total_ms=11.453` 相近，只能说明时间覆盖。不能从中扣除假定执行的 38 层 MoE AR 来推算非 AR 开销。
- 路径修正：`seams.cpp:919` 的 `tp3_shared_stream` 异步流与 `s_tp3_sh_pre/post` 跨流同步仅在 `rows > kSymTp3MaxRows`（Prefill）启用，`rows=4` Verify 不走该路径。

### 5.3 `L1`（此前 `[ar-fp32-l0]` `idx=0` 误标为 `L0`）`fo` / `routed` / `wts` 拆解铁证（`ctrl` vs `sb2`）
- `exp_rot` 在 `L0`（`-0.285956`）和 `L1`（`+0.864823`）与 `ctrl` 精确 6 位小数一致（`d=+0.000000`），`L2` 才开始偏离（`-0.007024`）、`L5` 出现首次路由翻转。
- `L1`（由 `crh-pre`/`crh-post` 证实 `idx=0` 实为 `L1`；真正 `L0` 入口 `e->xn_` 在 `ctrl` 与 `sb2` 间 6 位小数一致）`rows=512` 实测拆解（`DEBUG_AR_FP32=1`，`ctrl` vs `sb2`）：
  - `ctrl rank=0`: `fo_sum32=-0.032164`, `fo_l2=0.228026`, `rt_sum32=0.187980`, `rt_l2=0.311114`, `wts=[0.159656,0,0,0.119943,0,0,0,0]`
  - `ctrl rank=1`: `fo_sum32=-0.107562`, `fo_l2=0.189568`, `rt_sum32=-0.398204`, `rt_l2=0.387277`, `wts=[0,0,0.146409,0,0.119470,0.112680,0.092696,0.091473]`
  - `ctrl rank=2`: `fo_sum32=0.000000`, `fo_l2=0.000000`, `rt_sum32=0.063994`, `rt_l2=0.190970`, `wts=[0,0.157672,0,0,0,0,0,0]`
  - `sb2 rank=0`: `fo_sum32=-0.040283`, `fo_l2=0.226308`, `rt_sum32=0.174726`, `rt_l2=0.312395`, `wts=[0.159631,0,0,0,0.120116,0,0,0]`
  - `sb2 rank=1`: `fo_sum32=0.000000`, `fo_l2=0.000000`, `rt_sum32=-0.392020`, `rt_l2=0.387675`, `wts=[0,0,0.145683,0.120456,0,0.112558,0.092556,0.091465]`
  - `sb2 rank=2`: `fo_sum32=-0.105934`, `fo_l2=0.188347`, `rt_sum32=0.061092`, `rt_l2=0.191641`, `wts=[0,0.157536,0,0,0,0,0,0]`
- 结论：
  1. `sh_off=256` 权重切分正确（`ctrl r1 fo_l2=0.189568` vs `sb2 r2 fo_l2=0.188347`）；
  2. 专家 `115` 与 `50` 路由权重仅差 `0.000473`（`ctrl: 0.119943 vs 0.119470`；`sb2: 0.120116 vs 0.120456`），极小上游扰动即可互换；
  3. 连未改动任何配置的 `rank=0` `fo_sum32`（`-0.032164 -> -0.040283`）与全部 8 个 `wts` 在 `L0` 就同时变化，表明差异来自 `L0` MoE 之前的共同输入（`L0` Attention / `xn` / 跨 run 差异）。

### 5.4 本轮新增实测（MoE/GR 开关 A/B、`rocprofv3` 拆解与 `GRAPH=1` 根因）

#### MoE `rows=4` 同轮配对 A/B（`sb2_exp_rot`、`b2_long_2016`、`--max-new 32`）
- **`HERD_MUSA_MOE_DEDUP_SUBR2=0`**（源码默认 ON）：双轮配对下 `B=2 verify_ms` 从 `12.023` 降至 **`11.787 ms`（`-0.236 ms / -1.97%`）**，`avg_beat_ms` 从 `13.166` 降至 **`12.910 ms`（`-0.256 ms / -1.94%`）**，`accept=17/40 (42.5%)`，2 轮 × 2 槽 × 32 tokens **`TOKS_EXACT_EQUAL=True`**（目前唯一已确认的纯加速开关）。
- **`HERD_ROCM_MOE_R4_PREQUANT=1`**（新建默认 OFF 开关，叠加 `subr2=0`）：`verify_ms` 从 `11.812`（R1 `11.797` / R2 `11.827`）升至 `11.916 ms`（R1 `11.906` / R2 `11.925`，**`+0.104 ms / +0.88%`**），`TOKS_EXACT_EQUAL=True`，保持默认 OFF。

#### GR 融合开关 4 组同轮配对 A/B（`.71:/tmp/gr_ab_results.json`）
全部配置基于 `sb2_exp_rot` + `HERD_MUSA_MOE_DEDUP_SUBR2=0` + `GRAPH=0`，每组 2 轮；全部 **`accept=17/40 (42.5%)`** 且 **`TOKS_EXACT_EQUAL=True`**，退出后 `No KFD PIDs currently running`：

| 配置 | 均值 `avg_beat_ms` | 均值 `verify_ms` | `B=1 tail` (ms) | vs `ctrl` (`verify`) | 结论 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `ctrl`（`FUSE_FINISH=1`, `FUSE_PREP_DOWN=0`） | `12.933` | `11.804` | `9.112` | — | 最优，保持默认 |
| `no_ff`（`HERD_MUSA_GR_FUSE_FINISH=0`） | `13.024` | `11.866` | `9.368` | `+0.062` (`+0.53%`) | gfx1030 上变慢（与 S80 相反），保持默认 ON |
| `fpd2`（`HERD_MUSA_GR_FUSE_PREP_DOWN=2`） | `12.950` | `11.825` | `9.171` | `+0.022` (`+0.19%`) | 等价略慢，保持默认 OFF |
| `both`（`FUSE_FINISH=0` + `FUSE_PREP_DOWN=2`） | `12.994` | `11.850` | `9.360` | `+0.046` (`+0.39%`) | 无额外收益 |

#### `rocprofv3` `B=2 verify rows=4` 稳态拆解与口径校准（`.71:/tmp/prof_r4/r4_kernel_trace.csv`）
- 稳态窗口按 `imma_u4_c64_prequant_256cta_rN_kernel<4>`（`GridX=122880` 600 次 + `98304` 200 次，共 800 次 = 20 beats × 40 层）锁定在 `Agent 1 idx=[11203..33175]`（`span=441.606 ms`, `avg_beat=22.08 ms`；GPU0/1/2 busy 分别为 `319.083 / 239.993 / 280.590 ms`）。
- **AR 到达偏斜实证与口径修正**：扣除 `ar1024` 后三卡计算 busy 几乎相等（GPU0 `191.6` / GPU1 `189.5` / GPU2 `199.7 ms`）；GPU1 利用率 `54.3%` 属 AR 自旋时长补数，独立证据为 `799` 次对齐 `ar1024` 中 GPU0 最先到达 `448/799`（平均自旋等待 `144.25 us`）、GPU1 最后到达 `479/799`（`wait_med=0 us`）、GPU2 最后到达 `244/799`。
- **重要口径校准**：`sym_tp3_allreduce_perrow_fp16_kernel` 属 spin-wait 内核，受 `rocprofv3` 放大约 `6.7×`（prof 下 `159.55 us/call`, `127.483 ms`, `39.95%`；无 prof `verify-prof` 实测仅 `23.9 us/call`, `0.955 ms/beat ≈ 8.3%`）。Top-1 占比不能作为真实瓶颈占比。
- **除 AllReduce 外三大计算热点**（Agent 1，20 beats 稳态合计约 `188.6 ms`）：
  1. **Grouped/Shared MoE (`imma_gr_*`，每层 2 次)**：`finish_up_128cta<4>` (`20.370 ms`, `12.60 us`, `40 VGPR`) + `down_prequant<4>` (`14.561 ms`, `9.11 us`, `48 VGPR`) + 两个 `prep_norm_quant` (`4.164 + 2.797 = 6.961 ms`) = **`41.892 ms`**。
  2. **Routed MoE (`dedup` + `router_shgate`)**：`gu_sk2_dedup_rN_256<4>` (`17.003 ms`, `21.28 us`, `88 VGPR`) + `down_fw256_dedup_inline_q512<4>` (`11.503 ms`, `14.40 us`, `64 VGPR`) + `router_shgate_fast<4>` (`11.106 ms`, `13.90 us`, `48 VGPR`) = **`39.612 ms`**。
  3. **Attention 与 Linear (GDN)**：`attn_value_t` (`11.052 ms`) + `attn_score` (`6.935 ms`) + `attn_softmax` (`2.910 ms`) + `gdn_state_seqs<4>` (`6.260 ms`) + `conv4_silu_seqs` (`2.883 ms`) = **`30.040 ms`**。

#### `GRAPH=1` 语义分叉根因定位（`scout-graph-bug`）
- `GRAPH=1` 与 `GRAPH=0` 在 `index=[0,1,2]` 一致，在 `index=3` 确定性分叉（`slot0`: `95779` vs `112647`；`slot1`: `98868` vs `134863` 且从 `index=6` 起陷入 5-token 循环）。
- 高嫌疑根因：`fill_tp3_vkey`（`seams.cpp:19411-19426`）与 `fill_tp3_dkey`（`seams.cpp:19684-19699`）未编码精确的 `pos_`/`at_`（`Qwen4::head_key` 在 GDN 层固定返回 `0`，非 GDN 层仅返回 `room_key(n)` 分桶尺寸）；`build_work` 仅在 capture 时运行一次，replay 时若任意算子固化了宿主侧 `pos_`/`at_` 标量参数就会误命中复现错误。（**已于 §5.5 通过 `HERD_ROCM_TP3_GRAPH_PLE_OUTSIDE=1` 彻底修复，`TOKS_EXACT_EQUAL=True`**。）

### 5.5 `GRAPH=1` 根因破案、最小修复与实测大捷（`HERD_ROCM_TP3_GRAPH_PLE_OUTSIDE=1`）

- **根因实锤（`[tp3-glog]` + `VKEY_AT` 二分）**：
  - `HERD_ROCM_TP3_GRAPH_VKEY_AT=v/d` 二分确认 Bug 100% 位于 `verify`（`v` 恢复 `accept=17/40, draft_ms=0.805 ms, TOKS_EXACT_EQUAL=True`；`d` 仍复现 `accept=18/43, beats=23`）。
  - `[tp3-glog]` 显示 `call=0..11` 全部为 **`has_ple=1/1/1 hit=111`**；`seams.cpp` 的 `sym_tp3_run_rows_trio` 将 `e->begin_step(tokens, n)` 放进 `build_work`（HIP Graph capture 体）内，`replay` 时跳过 CPU 上的 `prepare_ple()`，导致 `ple_emb_` 与 `ple_ring_` 冻结在 `call=0` 的 token 上。
- **最小修复（零 `third_party/upstream` 改动）**：在 `features/grouped-moe/src/seams.cpp` 新增默认 OFF、fail-closed 开关 `HERD_ROCM_TP3_GRAPH_PLE_OUTSIDE=1`，开启时在进入 graph lookup/capture/replay 之前提前为三卡执行 `e->begin_step(tokens, n)`，并在 `build_work` 内跳过。
- **双轮配对实测（`.71:/tmp/ple_fix_ab_results.json`，`sb2_exp_rot` + `HERD_MUSA_MOE_DEDUP_SUBR2=0`，`b2_long_2016`、`--max-new 32`、`--rounds 2`）**：

| 配置 | 均值 `avg_beat_ms` | 均值 `verify_ms` | `B=1 tail` (ms) | `capture_ok` | `accept` | `TOKS_EXACT_EQUAL` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `g0` (`GRAPH=0`) | `12.934` | `11.800` | `9.142` | `0` | `17/40 (42.5%)` | ref |
| `g1_fix` (`GRAPH=1`, `PLE_OUTSIDE=1`) | **`12.152`** | **`11.065`** | **`8.567`** | **`12`** | **`17/40 (42.5%)`** | **`True`** |
| **净变化** | **`-0.782` (`-6.05%`)** | **`-0.735` (`-6.23%`)** | **`-0.576` (`-6.30%`)** | 零重捕获 | 完全一致 | 逐位一致 |

- **累计收益与达成率更新**（`vram_floor_ms=4.412 ms`）：
  - 叠加 `HERD_MUSA_MOE_DEDUP_SUBR2=0`（`-0.236 ms`）相对初始基线（`verify=12.023 ms`, `avg_beat=13.166 ms`）已累计直降 **`-0.958 ms (-7.97%)` verify** / **`-1.014 ms (-7.70%)` avg_beat**；继续叠加 `R4_N512=1` 后累计直降 **`-1.017 ms (-8.46%)` verify** / **`-1.071 ms (-8.13%)` avg_beat**（详见 §5.6）。
  - `1-CTA 4-row fp16 线性` (`10.348 ms`)：**`93.52%`**；`2-row × 2` (`10.551 ms`)：**`95.35%`**；`optimistic` (`7.488 ms`)：**`67.67%`**（注：`vprof6` 单拍已计入 `42` 次 AR 为 `1.013 ms/拍`，不与跨多拍的 `vprof4` 直接相加）。

### 5.6 `R4_N512`、纯 Decode 复测与 `SORT_FAST`/`ZERO_BAR_FUSED` 配对 A/B

- **`HERD_ROCM_DENSE_256CTA_R4_N512=1`（默认 OFF + fail-closed，`.71:/tmp/n512_ab_results.json`）**：在 `sb2_exp_rot + SUBR2=0 + GRAPH=1 + PLE_OUTSIDE=1` 基线上，双轮配对 `b2_long_2016 --max-new 32`：
  - `ctrl`：`avg_beat_ms=12.143`（`12.139 / 12.146`），`verify_ms=11.055`（`11.045 / 11.064`），`tail verify_ms=8.516`（`8.537 / 8.494`），`capture_ok=12`，`accept=17/40 (42.5%)`。
  - `n512`：`avg_beat_ms=12.095`（`12.117 / 12.072`，**`-0.048 ms / -0.40%`**），`verify_ms=11.006`（`11.013 / 10.999`，**`-0.049 ms / -0.44%`**），`tail verify_ms=8.532`（`8.530 / 8.533`），`capture_ok=12`，`accept=17/40 (42.5%)`，**`TOKS_EXACT_EQUAL=True`**。
  - 相对初始基线（`verify=12.023 ms`, `avg_beat=13.166 ms`）累计净降 **`-1.017 ms (-8.46%)` verify** / **`-1.071 ms (-8.13%)` avg_beat**。
- **`B=1` 纯 Decode 配对复测（`.71:/tmp/pdec_g1fix_ab.json`，`--window 1 --no-draft --follow`）**：
  - `g0`（`GRAPH=0`）：`129.39 / 129.65 tok/s`，均值 **`129.52 tok/s`**。
  - `g1_fix`（`GRAPH=1 + PLE_OUTSIDE=1`）：`130.88 / 129.87 tok/s`，均值 **`130.38 tok/s`**（**`+0.86 tok/s / +0.66%`**）；`g1fix_diag` 为 `130.00 tok/s`（诊断行未打印 `capture-ok`）。
- **`HERD_ROCM_MOE_SORT_FAST=1` 与 `HERD_MUSA_MOE_ZERO_BAR_FUSED=1` 双轮配对 A/B（`.71:/tmp/sf_zbf_ab_results.json`，叠加于 `sb2_exp_rot + SUBR2=0 + GRAPH=1 + PLE_OUTSIDE=1 + R4_N512=1`）**：

| 配置 | 均值 `avg_beat_ms` | 均值 `verify_ms` | `B=1 tail verify_ms` | vs `ctrl` (`verify`) | `capture_ok` | `accept` | `TOKS_EXACT_EQUAL` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `ctrl` | `12.113` | `11.022` | `8.473` | — | `12` | `17/40 (42.5%)` | ref |
| `sort_fast`（`HERD_ROCM_MOE_SORT_FAST=1`） | `12.094` | `11.027` | `8.572` | `+0.005` (`+0.05%`) | `12` | `17/40 (42.5%)` | `True` |
| `zero_bar`（`HERD_MUSA_MOE_ZERO_BAR_FUSED=1`） | `12.149` | `11.046` | `8.494` | `+0.024` (`+0.22%`) | `12` | `17/40 (42.5%)` | `True` |

  - 结论：两开关在 `verify_ms` 上均无正收益（且 `ZERO_BAR_FUSED` 要求 `!sh_is_tp2_256`），均保持默认 OFF。
- **`HERD_ROCM_DENSE_PQ256_NPAD4608=0/1` 双轮配对 A/B（`.71:/tmp/pq4608_ab_results.json`，叠加于 `sb2_exp_rot + SUBR2=0 + GRAPH=1 + PLE_OUTSIDE=1 + R4_N512=1`）**：
  - `ctrl`（`NPAD4608=0`, 保持 `n_pad <= 4096`）：`avg_beat_ms=12.124`（`12.123 / 12.125`），`verify_ms=11.026`（`11.026 / 11.026`），`tail verify_ms=8.609`（`8.493 / 8.725`），`capture_ok=12`，`accept=17/40 (42.5%)`。
  - `pq4608`（`NPAD4608=1`, 放宽至 `n_pad <= 4608`）：`avg_beat_ms=12.137`（`12.135 / 12.139`，`+0.013 ms / +0.11%`），`verify_ms=11.036`（`11.041 / 11.031`，`+0.010 ms / +0.09%`），`tail verify_ms=8.549`（`8.554 / 8.544`），`capture_ok=12`，`accept=17/40 (42.5%)`，`TOKS_EXACT_EQUAL=True`。
  - 结论：无正收益（微弱回退 `+0.010 ms` verify），保持默认 OFF（`4096`）。
- **口径排除说明与严格 `n=800` 对齐 AR 倾斜结果**：先前按 `span<=5ms` 过滤计算的 `prof_r4` vs `prof_r4_g1fix` AR `wait_mean` 因样本留存严重失衡（`kept=28/1044` vs `kept=627/1044`），口径不可比，**不予采信或引用**。在相同 `Grid_Size_X==1024` 严格对齐的 `n=800` 稳态窗口上重算结果如下：
  - `GRAPH=0`（`prof_r4`）：`first={A1:449, A2:148, A3:203}`、`last={A1:76, A2:480, A3:244}`、`wait_mean_us={A1:144.16, A2:47.86, A3:88.87}`、`wait_med_us={A1:130.59, A2:0.0, A3:60.47}`。
  - `GRAPH=1+PLE_OUTSIDE=1`（`prof_r4_g1fix`）：`first={A1:249, A2:426, A3:125}`、`last={A1:201, A2:160, A3:439}`、`wait_mean_us={A1:71.27, A2:33.74, A3:8.17}`、`wait_med_us={A1:11.33, A2:16.17, A3:0.0}`。
  - 关键发现：`g1_fix` 将 A1 等待减半（均值 `144.16 -> 71.27 us`，中位数 `130.59 -> 11.33 us`），瓶颈由 A2 转移至 **A3（`last=439/800`）**；源码排查定位到 `imma_u4_experts.hip:20182` 的 `n_pad <= 4096` 导致 A3 上 **600 次** `n_out=4608` 调用错过 `prequant_256cta`，但实测放宽开关 `PQ256_NPAD4608=1` 无正收益。
- **`HERD_ROCM_MOE_GU_R4_LOWVGPR=0/1` 遮蔽 Bug 修复、VGPR 对比与双轮配对 A/B（`.71:/tmp/guvgpr_ab_results.json`，叠加于 `sb2_exp_rot + SUBR2=0 + GRAPH=1 + PLE_OUTSIDE=1 + R4_N512=1`）**：
  - 源码修复（`.71:/home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/src/imma_u4_experts.hip`，备份于 `/tmp/bak_gu_vgpr/imma_u4_experts.hip`）：修复 `12187` 行多余 `)` 及删除 `else` 分支第 `6073-6074` 行重复声明 `unsigned int ag0..au3 = 0u;` 遮蔽 Bug；重编 `BUILD_RC=0`（二进制 `/home/kunweiz/PolyStrataHerd-rocm/build/rocm-gfx1030/upstream/strata-poly`，`45M`，`Dec 21 21:02`）。
  - `llvm-readelf -n` 资源对比（`imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernelILi4E...`，`MaxWG=256`, `LDS=2176`, `Priv=0`, `VSpill=0`, `SSpill=0`）：`LOW_VGPR=false` 下 `HAS_SHARED=true` 为 `VGPR=83, SGPR=74`、`HAS_SHARED=false` 为 `VGPR=90, SGPR=34`；`LOW_VGPR=true` 下 `HAS_SHARED=true` 为 `VGPR=70, SGPR=73`、`HAS_SHARED=false` 为 `VGPR=77, SGPR=34`（差值 **`VGPR -13`**，0 spill）。
  - 双轮交替配对实测（`b2_long_2016 --max-new 32 --rounds 1`，`TOKS_EXACT_EQUAL=true`，`accept=17/40 (42.5%)`，`capture_ok=12`，`rc=0`）：
    - `ctrl`（`r1`: `avg_beat_ms=12.130 / draft_ms=0.803 / verify_ms=11.009 / commit_ms=0.318 / tail_verify_ms=8.713`；`r2`: `12.103 / 0.805 / 11.002 / 0.296 / 8.527`）→ 均值 `avg_beat_ms=12.1165 / draft_ms=0.804 / verify_ms=11.0055 / commit_ms=0.307 / tail_verify_ms=8.6200`。
    - `guvgpr`（`r1`: `avg_beat_ms=12.107 / draft_ms=0.800 / verify_ms=11.003 / commit_ms=0.304 / tail_verify_ms=8.479`；`r2`: `12.098 / 0.810 / 10.997 / 0.291 / 8.518`）→ 均值 `avg_beat_ms=12.1025 / draft_ms=0.805 / verify_ms=11.0000 / commit_ms=0.2975 / tail_verify_ms=8.4985`。
    - 净变化（`guvgpr - ctrl`）：`avg_beat_ms -0.0140 ms (-0.12%)`，`verify_ms -0.0055 ms (-0.05%)`，`tail_verify_ms -0.1215 ms (-1.41%)`。
  - 结论：VGPR 下降 13 且 0 spill，但 `verify_ms` 仅 `-0.0055 ms (-0.05%)`（噪声范围内），保持默认 OFF。
- **`HERD_MUSA_MOE_DEDUP_DOWN_R64=0/1` 零改动双轮配对 A/B（`.71:/tmp/r64_ab_results.json`，叠加于 `sb2_exp_rot + SUBR2=0 + GRAPH=1 + PLE_OUTSIDE=1 + R4_N512=1`）**：
  - 资源对比（`llvm-readelf -n`, `R=4`, 0 spill）：`down_fw256` 为 `HAS_SHARED=true VGPR=62, SGPR=54, LDS=2240`、`false VGPR=70, SGPR=30, LDS=2240`；`down_r64` 为 `HAS_SHARED=true VGPR=38, SGPR=42, LDS=1232`、`false VGPR=39, SGPR=30, LDS=1232`（**`VGPR -24/-31`**、**`LDS -1008 B`**）。
  - 双轮交替配对实测（`b2_long_2016 --max-new 32 --rounds 1`，`TOKS_EXACT_EQUAL=true`，`accept=17/40 (42.5%)`，`capture_ok=12`，`rc=0`，`beats=20`）：
    - `ctrl`（`r1`: `avg_beat_ms=12.119 / draft_ms=0.798 / verify_ms=11.009 / commit_ms=0.312 / tail_verify_ms=8.487`；`r2`: `12.090 / 0.790 / 11.002 / 0.298 / 8.728`）→ 均值 `avg_beat_ms=12.1045 / verify_ms=11.0055 / tail_verify_ms=8.6075`。
    - `r64`（`r1`: `avg_beat_ms=12.100 / draft_ms=0.795 / verify_ms=11.011 / commit_ms=0.293 / tail_verify_ms=8.536`；`r2`: `12.130 / 0.814 / 11.013 / 0.304 / 8.512`）→ 均值 `avg_beat_ms=12.1150 / verify_ms=11.0120 / tail_verify_ms=8.5240`。
    - 净变化（`r64 - ctrl`）：`avg_beat_ms +0.0105 ms (+0.09%)`，`verify_ms +0.0065 ms (+0.06%)`，`tail_verify_ms -0.0835 ms (-0.97%)`。
  - 结论：尽管 `down_r64` 较 `fw256` 降低 `24/31` VGPR 与 `1008 B` LDS，但在 gfx1030 上无正收益；保持 `HERD_MUSA_MOE_DEDUP_DOWN_R64` 默认 OFF，放弃 `n_in=256` 重构。
- **`HERD_ROCM_GR_FINISH_P1_PAR4=0/1` 编译资源与双轮 ABBA 配对 A/B（`.71:/tmp/finish_p1_ab_results.json`，叠加于 6 开关栈）**：
  - 资源对比（`imma_repack.hip.o` 内嵌 AMDGPU ELF `llvm-readelf -n`, `R=4, MaxWG=256, Priv=0, VSpill=0, SSpill=0`）：对照 `<4, false, false, false>` 为 `VGPR=36, SGPR=30, LDS=1120`；新版 `<4, false, false, true>` 为 `VGPR=36, SGPR=23 (-7), LDS=1312 (+192 B)`。
  - 双轮配对实测（`TOKS_EXACT_EQUAL=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl` 均值 `avg_beat_ms=12.1465 / verify_ms=11.0420`（`12.120/11.015`, `12.173/11.069`）；`p1_par4` 均值 `avg_beat_ms=12.0200 / verify_ms=10.9205`（`12.021/10.911`, `12.019/10.930`）；净收益 `verify_ms` **`-0.1215 ms (-1.10%)`**、`avg_beat_ms` **`-0.1265 ms (-1.04%)`**。
  - 三卡负载遥测（彻底排除 `card2` 热降频）：`card0` junction max `48°C` / sclk max `2282–2313 MHz` / power max `149–174 W`；`card1` junction max `45°C` / sclk max `2263–2277 MHz` / power max `133–158 W`；`card2` junction max `65°C` / sclk max `2278–2303 MHz` / power max `141–177 W`；三卡 max `mclk` 均为 `1000 MHz`。
  - 结论：稳定正收益且逐位一致，纳入最优栈（开关保持默认 OFF + fail-closed）。
- **`HERD_ROCM_GR_DOWN_FULLSMEM=0/1` 编译资源与双轮 ABBA 配对 A/B（`.71:/tmp/down_smem_ab_results.json`，叠加于 7 开关栈）**：
  - 资源对比（`imma_repack.hip.o` 内嵌 AMDGPU ELF `llvm-readelf -n`, `R=4, MaxWG=256, Priv=0, VSpill=0, SSpill=0`）：对照 `<4, false, false>` 为 `VGPR=46, SGPR=27, LDS=2304`；新版 `<4, false, true>` 为 **`VGPR=37 (-9), SGPR=20 (-7), LDS=8448`**（4 WG/CU 内）。
  - 双轮配对实测（`TOKS_EXACT_EQUAL=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl` 均值 `avg_beat_ms=12.0165 / verify_ms=10.9305`（`12.026/10.937`, `12.007/10.924`）；`down_fullsmem` 均值 `avg_beat_ms=11.9935 / verify_ms=10.8835`（`11.970/10.871`, `12.017/10.896`）；净收益 `verify_ms` **`-0.0470 ms (-0.43%)`**、`avg_beat_ms` **`-0.0230 ms (-0.19%)`**。
  - 结论：稳定正收益且逐位一致，纳入 **8 开关最优栈**（开关保持默认 OFF + fail-closed）。
- **最新达成率同步（8 开关 `down_fullsmem` `verify=10.884 ms`, `avg_beat=11.994 ms`, `vram_floor_ms=4.412 ms`）**：`1-CTA 4-row fp16 线性`（`10.348 ms`）**`95.08%`**，`2-row × 2`（`10.551 ms`）**`96.94%`**，`optimistic`（`7.488 ms`）**`68.80%`**（距 80% 门槛 `9.360 ms` 差 **`-1.524 ms`**；相对最初基线 `verify=12.023 ms / avg_beat=13.166 ms` 累计 **`-1.140 ms (-9.48%)` / `-1.173 ms (-8.91%)`**）。
- **`HERD_ROCM_U8_C64_FW_VEC_LOAD=0/1` 双轮 ABBA 配对 A/B（`.71:/tmp/u8_vl_ab_results.json`，叠加于 8 开关栈）**：
  - 改动（`imma_repack.hip`, 备份 `/tmp/bak_u8_u4load/`）：为 `imma_u8_c64_fw_rN_kernel<128, true, 4, 512>` 新增默认 OFF + fail-closed 开关 `HERD_ROCM_U8_C64_FW_VEC_LOAD`，在 `n_in == 2048` 且 `(uintptr_t(x_u32) & 15u) == 0u` 时以 128T `uint4` 向量化搬运 `smem`。
  - 双轮配对实测（`TOKS_EXACT_EQUAL=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl` 均值 `avg_beat_ms=11.9595 / verify_ms=10.8645`（`11.953/10.853`, `11.966/10.876`）；`u8_vl` 均值 `avg_beat_ms=11.9040 / verify_ms=10.8010`（`11.918/10.818`, `11.890/10.784`）；净收益 `verify_ms` **`-0.0635 ms (-0.58%)`**、`avg_beat_ms` **`-0.0555 ms (-0.46%)`**。
  - 结论：稳定正收益且逐位一致，纳入 **9 开关最优栈**。
- **`HERD_ROCM_ROUTER_R4_OPT=0/1` 双轮 ABBA 配对 A/B（`.71:/tmp/router_r4_ab_results.json`，叠加于 9 开关栈）**：
  - 改动（`imma_repack.hip`, 备份 `/tmp/bak_router_r4_opt/`）：为 `imma_u8_router_shgate_fast_rN_kernel<*, 4>` 新增默认 OFF + fail-closed 开关 `HERD_ROCM_ROUTER_R4_OPT`，将 Phase 1 量化改为 1-pass `float4 vv[8]` 寄存器复用（消除二次全局 `x4` 读取），并将 Phase 2 `kt += 8` 的 4 轮权重 `uint4` 加载改为一次性并发预取并完全展开。
  - 双轮配对实测（`TOKS_EXACT_EQUAL=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl` 均值 `avg_beat_ms=11.8695 / verify_ms=10.7790`（`11.882/10.794`, `11.857/10.764`）；`router_r4_opt` 均值 `avg_beat_ms=11.8580 / verify_ms=10.7365`（`11.857/10.735`, `11.859/10.738`）；净收益 `verify_ms` **`-0.0425 ms (-0.39%)`**、`avg_beat_ms` **`-0.0115 ms (-0.10%)`**（`tail_verify_ms` 均值 `8.653 -> 8.514 ms`）。
  - 结论：稳定正收益且逐位一致，纳入 **10 开关最优栈**。
- **最新达成率同步（10 开关 `router_r4_opt` `verify=10.7365 ms`, `avg_beat=11.8580 ms`, `vram_floor_ms=4.412 ms`）**：`1-CTA 4-row fp16 线性`（`10.348 ms`）**`96.38%`**，`2-row × 2`（`10.551 ms`）**`98.27%`**，`optimistic`（`7.488 ms`）**`69.75%`**（距 80% 门槛 `9.360 ms` 差 **`-1.3765 ms`**；相对最初基线 `verify=12.023 ms / avg_beat=13.166 ms` 累计 **`-1.2865 ms (-10.70%)` / `-1.3080 ms (-9.93%)`**）。
- **`HERD_ROCM_U4_C64_FW_VEC_LOAD=0/1` 止损 ABBA 配对 A/B（`.71:/tmp/u4_vl_ab_results.json`，叠加于 10 开关栈）**：
  - 改动（`imma_u4_experts.hip`, 备份 `/tmp/bak_u4_fw_vl/`）：仅针对 `rows=4` 命中的 `imma_u4_c64_fw_rN_kernel<256, true, 4, 512>`（带 `n_in==2048` 与 16B 对齐守卫）以 256T 2 轮 `uint4` 向量化搬运 `smem`。
  - 双轮配对实测（`TOKS_EXACT_EQUAL=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl` 均值 `avg_beat_ms=11.9320 / verify_ms=10.7795`（`11.869/10.767`, `11.995/10.792`）；`u4_vl` 均值 `avg_beat_ms=11.8785 / verify_ms=10.7755`（`11.891/10.772`, `11.866/10.779`）；净变化 `verify_ms -0.0040 ms (-0.04%)`（噪声内）。
  - 结论：无明确正收益（仅 A3 `n=599` 命中且 256T 搬运已较快），保持默认 OFF 止损。
- **`HERD_ROCM_MOE_GU_R4_FULLSMEM=0/1` 双轮 ABBA 配对 A/B（`.71:/tmp/gu_fs_ab_results.json`，叠加于 10 开关栈）**：
  - 改动（`imma_u4_experts.hip`, 备份 `/tmp/bak_gu_fullsmem/`）：为全场最大单一算子 `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<4>` 新增默认 OFF + fail-closed 开关 `HERD_ROCM_MOE_GU_R4_FULLSMEM`，将 `sm.sx` 扩至 `2048 u32 (8 KiB)` 按 `p` 分块存放，把 K 循环从 **7 个 `__syncthreads()` 压缩为 1 个**，让 8 步 `uint4` 权重 2-deep ping-pong 预取不再被 barrier 阻断并释放 `q0_0..q1_3` 寄存器。
  - 双轮配对实测（`TOKS_EXACT_EQUAL=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl` 均值 `avg_beat_ms=11.8870 / verify_ms=10.7795`（`11.886/10.783`, `11.888/10.776`）；`gu_fs` 均值 `avg_beat_ms=11.8340 / verify_ms=10.7210`（`11.818/10.715`, `11.850/10.727`）；净收益 `verify_ms` **`-0.0585 ms (-0.54%)`**、`avg_beat_ms` **`-0.0530 ms (-0.45%)`**。
  - 结论：稳定正收益且逐位一致，纳入 **11 开关最优栈**。
- **最新达成率同步（11 开关 `gu_fs` `verify=10.7210 ms`, `avg_beat=11.8340 ms`, `vram_floor_ms=4.412 ms`）**：`1-CTA 4-row fp16 线性`（`10.348 ms`）**`96.52%`**，`2-row × 2`（`10.551 ms`）**`98.41%`**，`optimistic`（`7.488 ms`）**`69.84%`**（距 80% 门槛 `9.360 ms` 差 **`-1.3610 ms`**；相对最初基线 `verify=12.023 ms / avg_beat=13.166 ms` 累计 **`-1.3020 ms (-10.83%)` / `-1.3320 ms (-10.12%)`**）。
- **`HERD_ROCM_MOE_DOWN_R4_PARQ=0/1` 双轮 ABBA 配对 A/B（`.71:/tmp/down_parq_ab_results.json`，叠加于 11 开关栈）**：
  - 改动（`imma_u4_experts.hip`, 备份 `/tmp/bak_down_parq/`）：为 `imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<4>` 新增默认 OFF + fail-closed 开关 `HERD_ROCM_MOE_DOWN_R4_PARQ`，当 `k128 == 4` 时用 4 组 × 64 线程 `float4` 1-pass 并行量化全部 4 行（替代 4 次串行 `u4_quant_h512_256t_smem128`，将量化阶段从 `~16` 个 `__syncthreads()` 压缩至 `3` 个）。
  - 双轮配对实测（`TOKS_EXACT_EQUAL=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl` 均值 `avg_beat_ms=11.8770 / verify_ms=10.7330`（`11.918/10.719`, `11.836/10.747`）；`down_parq` 均值 `avg_beat_ms=11.7765 / verify_ms=10.6800`（`11.784/10.670`, `11.769/10.690`）；净收益 `verify_ms` **`-0.0530 ms (-0.49%)`**、`avg_beat_ms` **`-0.1005 ms (-0.85%)`**。
  - 结论：稳定正收益且逐位一致，纳入 **12 开关最优栈**。
- **最新达成率同步（12 开关 `down_parq` `verify=10.6800 ms`, `avg_beat=11.7765 ms`, `vram_floor_ms=4.412 ms`）**：`1-CTA 4-row fp16 线性`（`10.348 ms`）**`96.89%`**，`2-row × 2`（`10.551 ms`）**`98.79%`**，`optimistic`（`7.488 ms`）**`70.11%`**（正式突破 70% 大关！距 80% 门槛 `9.360 ms` 差 **`-1.3200 ms`**；相对最初基线 `verify=12.023 ms / avg_beat=13.166 ms` 累计 **`-1.3430 ms (-11.17%)` / `-1.3895 ms (-10.55%)`**）。
- **`HERD_ROCM_MOE_DOWN_R4_PF4=0/1` 止损 A/B（`.71:/tmp/run_down_pf4_ab.log`，叠加于 12 开关栈）**：
  - 改动（`imma_u4_experts.hip`, 备份 `/tmp/bak_down_pf4/`）：在 `PAR_Q4=true` 路径上当 `k128==4` 时提前并发预取全部 8 个 `uint4` 权重（`w0_0..w1_3`）并完全展开 4 轮 `dp_u4_r4`。
  - 单轮对照实测（`TOKENS_EQ=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl_r1` `avg_beat_ms=11.794 / verify_ms=10.703`；`pf_r1` `avg_beat_ms=12.023 / verify_ms=10.941`；净变化 `verify_ms` **`+0.238 ms (+2.22%)`**、`avg_beat_ms` **`+0.229 ms (+1.94%)`**。
  - 结论：提前驻留 8 个 `uint4`（额外 `32 VGPR` 压力）导致显著回归，已提前止损终止 `pf_r2` 并保持默认 OFF。
- **`HERD_ROCM_U8_FW256_Q2048_FULLSMEM=0/1` 双轮 ABBA 配对 A/B（`.71:/tmp/fw256_fs_ab_results.json`，叠加于 12 开关栈）**：
  - 双轮配对实测（`TOKS_EXACT_EQUAL=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl` 均值 `avg_beat_ms=11.7680 / verify_ms=10.6740`（`11.763/10.669`, `11.773/10.679`）；`fs` 均值 `avg_beat_ms=11.8155 / verify_ms=10.6680`（`11.874/10.682`, `11.757/10.654`）；净变化 `verify_ms -0.0060 ms (-0.06%)`、`avg_beat_ms +0.0475 ms (+0.40%)`。
  - 结论：噪声内/中性，保持默认 OFF。
- **`HERD_ROCM_TP3_QSA_SWAP_12=0/1` 止损 A/B（`.71:/tmp/run_qsa_swap12_ab.log`，叠加于 12 开关栈）**：
  - 改动：零重编启用现有开关，交换 rank 1（`A2`: `QSA(h=4,kv=2,wo_in=1024)`）与 rank 2（`A3`: `QSA(h=6,kv=1,wo_in=1536)`）的 QSA 分片，几何日志已确认生效。
  - 单轮对照实测（`rc=0`, `beats=20`）：`ctrl_r1` `avg_beat_ms=11.807 / verify_ms=10.681 / accept=17/40 (42.5%)`；`qs_r1` `avg_beat_ms=11.798 / verify_ms=10.705 / accept=19/40 (47.5%)`（`req 0 toks eq=False`）。
  - 结论：`verify_ms +0.024 ms` 且改变了浮点归约顺序导致输出 token 分叉，已早停并保持默认 OFF。
- **`HERD_ROCM_U4_PQ256_R4_FULLSMEM=0/1` 双轮 ABBA 配对 A/B（`.71:/tmp/u4_pq256_fs_ab_results.json`，叠加于 12 开关栈）**：
  - 改动（`imma_u4_experts.hip`, 备份 `/tmp/bak_u4_pq256_fs/`）：为 Decode 窗口 A3 第 10 热点 `imma_u4_c64_prequant_256cta_rN_kernel<4>` 新增默认 OFF + fail-closed 开关 `HERD_ROCM_U4_PQ256_R4_FULLSMEM`，将 `sm.sx` 扩至 `2048 u32 (8 KiB)` 并以 256T `uint4` 1-pass 搬运（带 `n_in<=2048 && (n_in&511)==0` 与 16B 对齐守卫），消除 K 循环内 `__syncthreads()`。
  - 双轮配对实测（`TOKS_EXACT_EQUAL=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl` 均值 `avg_beat_ms=11.8100 / verify_ms=10.7085`（`11.797/10.705`, `11.823/10.712`）；`fs` 均值 `avg_beat_ms=11.7675 / verify_ms=10.6740`（`11.771/10.664`, `11.764/10.684`）；净收益 `verify_ms` **`-0.0345 ms (-0.32%)`**、`avg_beat_ms` **`-0.0425 ms (-0.36%)`**。
  - 结论：稳定正收益且逐位一致，纳入 **13 开关最优栈**（开关保持默认 OFF + fail-closed）。
- **最新达成率同步（13 开关 `u4_pq256_fs` `verify=10.6740 ms`, `avg_beat=11.7675 ms`, `vram_floor_ms=4.412 ms`）**：`1-CTA 4-row fp16 线性`（`10.348 ms`）**`96.95%`**，`2-row × 2`（`10.551 ms`）**`98.85%`**，`optimistic`（`7.488 ms`）**`70.15%`**（距 80% 门槛 `9.360 ms` 差 **`-1.3140 ms`**；相对最初基线 `verify=12.023 ms / avg_beat=13.166 ms` 累计 **`-1.3490 ms (-11.22%)` / `-1.3985 ms (-10.62%)`**）。
- **`HERD_ROCM_LMHEAD_R4_OPT=0/1` 止损 A/B（`.71:/tmp/run_lmhead_r4_opt_ab.log`，叠加于 13 开关栈）**：
  - 改动（`imma_u4_experts.hip`, 备份 `/tmp/bak_lmhead_r4_opt/`）：在 `imma_u3_g256_dense_r4_32row_argmax_kernel` 中提前预取 `wm_base[w_slot]` 并展开 `step` / `p` 两层循环。
  - 单轮对照实测（`accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl_r1` `avg_beat_ms=11.766 / verify_ms=10.674 / draft_ms=0.795`；`opt_r1` `avg_beat_ms=12.174 / verify_ms=10.949 / draft_ms=0.922`；净变化 `verify_ms` **`+0.275 ms (+2.58%)`**、`avg_beat_ms` **`+0.408 ms (+3.47%)`**。
  - 结论：两层全展开显著抬高 VGPR/指令压力导致明显回归，已早停并保持默认 OFF。
- **`HERD_ROCM_GR_FINISH_P2_PF4=0/1` 止损 A/B（`.71:/tmp/run_finish_p2_pf4_ab.log`，叠加于 13 开关栈）**：
  - 改动（`imma_repack.hip`, 备份 `/tmp/bak_finish_p2_pf4/`）：在 Top-1 内核 `imma_gr_finish_up_128cta_rN_kernel<4, false, false, true>` 的 `k64==4` 分支一次性并发预取全部 4 个 `uint4` 权重并展开 4 步 `dp_u8_row`。
  - 单轮对照实测（`accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl_r1` `avg_beat_ms=11.754 / verify_ms=10.673 / tail=8.491`；`pf4_r1` `avg_beat_ms=11.798 / verify_ms=10.700 / tail=8.535`；净变化 `verify_ms` **`+0.027 ms (+0.25%)`**、`avg_beat_ms` **`+0.044 ms (+0.37%)`**、尾拍 `+0.044 ms`。
  - 结论：三项指标一致微幅变慢（并发驻留 4 个 `uint4` 反而逊于原 1-deep ping-pong），已早停并保持默认 OFF。
- **13 开关 `prof_r4_13sw` 追踪与 `ROCR_VISIBLE_DEVICES=0,2,1` 硬件反证（`.71:/tmp/prof_r4_13sw/r4_kernel_trace.csv`）**：
  - 严格 AR Skew（`n=800` 对齐，`Grid_Size_X==1024`）：`first={A1:240, A2:465, A3:95}`, `last={A3:515 (64.4%), A1:169, A2:116}`, `wait_mean={A1:81.32 us, A2:38.05 us, A3:7.28 us}`。
  - 剔除 spin-wait AR 后真实计算总耗时：`Agent 1=196.417 ms`, `Agent 2=191.252 ms`, `Agent 3=220.456 ms`（`A3 - A2 = +29.20 ms / +1.33 ms per beat`）。其中同工作量内核在 `A3` 上全面慢 `7–19%`，且 `rank=2` 因 `GDN(k=6,v=12)` 导致 `imma_u4_c64_fw_rN_kernel<256, true, 4, 512, false>` 耗时翻倍（`4.39 -> 8.80 ms`, `+4.41 ms`）。
  - **零重编物理卡对调实验（`ROCR_VISIBLE_DEVICES=0,2,1` vs `0,1,2`）**：`ctrl_012_r1` `avg_beat_ms=11.778 / verify_ms=10.678`；`swap_021_r1` `11.772 / 10.660`；`swap_021_r2` `11.790 / 10.687`（均值 `11.7810 / 10.6735`，差异仅 `-0.0045 ms`，`accept=17/40 (42.5%)`, `capture_ok=12`）。
  - 结论：反证排除“物理卡 `card2` 硬件差异”假说，`Agent 3` 在 13 开关追踪中全面偏慢与 `rank=2` 软件/调度/追踪结构相关（后续重点聚焦 `rank=2` 的 `GDN` 分片算子 `imma_u4_c64_fw_rN_kernel` 与主线程调度）。已早停 `ctrl_012_r2`。
- **`HERD_ROCM_DENSE_PQ256_NPAD4608=0/1` 协同双轮 ABBA（`.71:/tmp/pq4608_13sw_ab_results.json`，叠加于 13 开关最优栈）**：
  - 根因：`prof_r4_13sw` 揭示 `rank=0/1` 的 GDN 合并投影 `n_pad=3840` 命中 `u4_pq256_r4_fullsmem`，而 `rank=2` 因 `n_pad=4608 > 4096` 掉回旧内核 `imma_u4_c64_fw_rN_kernel<256, true, 4, 512>`（`gx=18432`, `8.798 ms`）。此前无 `U4_PQ256_R4_FULLSMEM` 时单测 `+0.010 ms`；现叠加两者零重编验证协同收益。
  - 双轮配对实测（`accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`ctrl` 均值 `avg_beat_ms=11.7920 / verify_ms=10.6850`（`11.783/10.673`, `11.801/10.697`）；`pq4608` 均值 `avg_beat_ms=11.7610 / verify_ms=10.6570`（`11.731/10.637`, `11.791/10.677`）；净收益 `verify_ms` **`-0.0280 ms (-0.26%)`**、`avg_beat_ms` **`-0.0310 ms (-0.26%)`**。
  - 结论：均值正收益（`-0.0280 ms`），但两臂区间略重叠（`pq_r2=10.677 > ctrl_r1=10.673`），标记为 **边际/待复测** 暂列第 14 候选开关（保持默认 OFF + fail-closed）。
- **最新达成率同步（14 开关 `pq4608` `verify=10.6570 ms`, `avg_beat=11.7610 ms`, `vram_floor_ms=4.412 ms`）**：`1-CTA 4-row fp16 线性`（`10.348 ms`）**`97.10%`**，`2-row × 2`（`10.551 ms`）**`99.01%`**，严格 `optimistic`（`7.488 ms`）**`70.26%`**（距 80% 门槛 `9.360 ms` 差 **`-1.2970 ms`**；相对最初基线 `verify=12.023 ms / avg_beat=13.166 ms` 累计 **`-1.3660 ms (-11.36%)` / `-1.4050 ms (-10.67%)`**）。
- **`power_dpm_force_performance_level=high` vs `auto` 零重编对照（`.71:/tmp/dpm_high_ab_results.json`，14 开关候选配置）**：
  - 实测（`accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：`auto_r1` `avg_beat_ms=11.880 / verify_ms=10.699 / tail=8.569`；`high_r1` `avg_beat_ms=12.275 / verify_ms=11.167 / tail=8.710`；净变化 `verify_ms` **`+0.468 ms (+4.37%)`**、`avg_beat_ms` **`+0.395 ms (+3.32%)`**。
  - 结论：锁 `high` 明显负收益，三卡已确认恢复回 `auto`。

### 5.7 第 14 开关晋升复测、微架构负结论与三卡带宽/KL 边界澄清

- **`HERD_ROCM_DENSE_PQ256_NPAD4608=0/1` 复测晋升（`.71:/tmp/pq4608_retest_ab_results.json`，叠加于 13 开关栈）**：
  - 四臂配对实测（`TOKS_EXACT_EQUAL=True`, `accept=17/40 (42.5%)`, `capture_ok=12`, `rc=0`, `beats=20`）：
    - `ctrl` 均值：`verify_ms=10.7095 ms`（`10.668 / 10.751`），`avg_beat_ms=11.8995 ms`（`11.904 / 11.895`）。
    - `pq4608` 均值：`verify_ms=10.6570 ms`（`10.651 / 10.663`），`avg_beat_ms=11.7615 ms`（`11.748 / 11.775`）。
  - 净收益：`verify_ms` **`-0.0525 ms (-0.49%)`**、`avg_beat_ms` **`-0.1380 ms (-1.16%)`**，两臂区间完全不重叠（`pq_max=10.663 < ctrl_min=10.668`），且 `pq` 均值 `10.6570 ms` 与前次独立 ABBA（`pq4608_13sw`: `10.6850 -> 10.6570 ms`）方向一致（`pq` 本轮两臂稳定在 `10.651–10.663 ms`，`ctrl` 跨轮波动约 `0.025–0.083 ms`）。正式晋升为 **第 14 开关**（保持默认 OFF + fail-closed）。
  - **14 开关栈达成率**：稳态 `verify_ms=10.6570 ms`（相对严格 `optimistic` `7.488 ms` 达成率 **`70.26%`**，距 80% 门限 `<= 9.360 ms` 差 **`-1.2970 ms`**；`1-CTA 4-row fp16 线性` **`97.10%`**，`2-row × 2` **`99.01%`**）。
- **本轮负收益/保持默认 OFF 项（`.71`，均叠加于 13 开关栈，`rocm-smi --showpids` 均无残留）**：
  - **`HERD_ROCM_GR_FINISH_UP_PF=1`**（`imma_gr_finish_up_128cta_rN_kernel<4,false,false,true,false,true>`，Phase 1 开头预取首批 `w_up` `uint4`）：四臂 ABBA（`/tmp/finish_up_pf_ab_results.json`, `toks_exact_equal=True`, `capture_ok=12`, `accept=17/40`）`ctrl` 均值 `10.6365 ms`（`10.640 / 10.633`）→ `pf` 均值 `10.6885 ms`（`10.691 / 10.686`），**`+0.0520 ms (+0.49%)`**，区间不重叠，保持默认 OFF。
  - **`HERD_ROCM_GR_PREP_DEDUP_MOE=1`**（拆出 `imma_gr_moe_combine_only_kernel` 消除 4× `fo`/`d_exp` 冗余）：四臂 ABBA（`/tmp/prep_dedup_ab_results.json`, `toks_exact_equal=True`, `capture_ok=12`, `accept=17/40`）`ctrl` 均值 `10.6775 ms`（`10.671 / 10.684`）→ `dedup` 均值 `10.7725 ms`（`10.766 / 10.779`），**`+0.0950 ms (+0.89%)`**，区间不重叠；额外 launch 栅栏与 `comb_buf`（32 KB/层）往返开销高于 4 CTA 重复读热点数据，保持默认 OFF。
  - **`HERD_ROCM_TP3_SHARED_BAL=0` vs `2`**（**单轮对照**，`/tmp/run_sb2_vs_sb0_ab.log`，`sb0_r2` 中途终止未做四臂 ABBA）：源码核实 `mode=0` 等价于将 `shared` 从 `rank=2` 移回 `rank=1`。实测 `sb2_r1` `verify_ms=10.667 ms`（`avg_beat_ms=11.750 ms`, `accept=17/40`）vs `sb0_r1` `verify_ms=10.792 ms`（`avg_beat_ms=11.872 ms`, `accept=16/40`），**`+0.125 ms`** 且 accept 分叉，保留 `SHARED_BAL=2`。
- **5 轮交错三卡 DRAM triad 复测（`.71:/tmp/triad_interleaved`）**：
  - Round 0–3 中 GPU 2（`442.4 / 444.0 / 444.1 / 444.2 GB/s`）与 GPU 0（`442.9 / 444.2 / 444.0 / 444.5 GB/s`）持平（GPU 1 稳定 `452.8–454.7 GB/s`）；仅 Round 4 出现 GPU 2 瞬态抖动掉速（`388.5 GB/s`），拉低均值至 `432.6 GB/s`（vs GPU 0 `444.0` / GPU 1 `454.1`）。排除 GPU 2 持久性物理显存带宽缺陷（注：运行前后 `rocm-smi` 均为空闲态 `sclk=0 / mclk=96/96/456 MHz`）。
- **归因与 KL 边界澄清**：
  - `A3` 上 `imma_u4_c64_fw_rN_kernel` 多出 `+6.19 ms` 的根因系 `n_pad=4608` 超出 `dense_pq256_npad_max=4096` 掉回旧核（`avg 13.99 vs 7.14 µs`）及调用数 `810 vs 720`，而非 `72 CTA` 尾波溢出（256 线程 `__launch_bounds__` 允许 ≥3 blocks/CU，180 槽 ≫ 72 CTA）。
  - `HERD_ROCM_TP3_AR_FP32_CAUSAL` 当前仅接入 Prefill bulk 核，未接入 Decode `perrow_fp16`（`musa_sym_tp3.hip:1097-1153`）。`run_kl_fp32_causal.log` 显示 `ctrl` 开启 FP32 causal 后相对 `vs_fp16_ref` 仍有 `kl_sh_mean=0.03816`，说明第 5 层（`2.146934`）→ 第 25 层（`12.152267`）的放大不仅源自 pre-AR FP16 截断。

### 5.8 第 15 开关晋升（`HERD_ROCM_U8_FW_N8_SK4=1`，小网格 Split-K 4-way）

- **`HERD_ROCM_U8_FW_N8_SK4=0/1` 四臂 ABBA 配对 A/B（`.71:/tmp/u8_fw_n8_ab_results.json`，叠加于 14 开关最优栈，含 `HERD_ROCM_DENSE_PQ256_NPAD4608=1`）**：
  - 改动（`imma_repack.hip`, 备份 `/tmp/bak_u8_fw_n8/imma_repack.hip`）：针对 `prof_r4_13sw` 定位的 `imma_u8_c64_fw_rN_kernel<128, true, 4, 512, true>` 小网格（`gx=512/1024/2048`, `wg=128`，仅 `4/8/16 CTA`）严重 under-occupancy 问题，新增 0-ULP `imma_u8_c64_fw_r4_sk4_n8_kernel`（`grid=(n_pad/8, y_blocks)`, `block=128`, 4-way `split-K`，将 CTA 规模提升至 `16/32/64`），并受默认 OFF + fail-closed 开关 `HERD_ROCM_U8_FW_N8_SK4` 控制。
  - 四臂实测（`rc=0`, `capture_ok=12`, `beats=20`, `accept=17/40 (42.5%)`, `toks_exact_equal=true`）：
    - `ctrl_r1`: `avg_beat_ms=11.834`, `draft_ms=0.799`, `verify_ms=10.729`, `commit_ms=0.305`。
    - `n8_r1`: `avg_beat_ms=11.507`, `draft_ms=0.798`, `verify_ms=10.420`, `commit_ms=0.289`。
    - `n8_r2`: `avg_beat_ms=11.555`, `draft_ms=0.816`, `verify_ms=10.432`, `commit_ms=0.308`。
    - `ctrl_r2`: `avg_beat_ms=11.790`, `draft_ms=0.806`, `verify_ms=10.684`, `commit_ms=0.300`。
  - 均值与净收益：`ctrl` 均值 `verify_ms=10.7065 ms / avg_beat_ms=11.8120 ms`；`n8` 均值 `verify_ms=10.4260 ms / avg_beat_ms=11.5310 ms`。净收益 `verify_ms` **`-0.2805 ms (-2.62%)`**、`avg_beat_ms` **`-0.2810 ms (-2.38%)`**，两臂 `verify_ms` 区间完全不重叠（`10.420–10.432` vs `10.684–10.729`），正式晋升为 **第 15 开关**（代码内保持默认 OFF + fail-closed）。
  - **15 开关栈达成率**：稳态 `verify_ms=10.4260 ms / avg_beat_ms=11.5310 ms`；`1-CTA 4-row fp16 线性`（`10.348 ms`）**`99.25%`**，`2-row × 2`（`10.551 ms`）**`101.20%`**（已超过该模型估计值），严格 `optimistic`（`7.488 ms`）**`71.82%`**（距 80% 门限 `<= 9.360 ms` 差 **`-1.0660 ms`**；相对最初基线 `verify=12.023 ms / avg_beat=13.166 ms` 累计 **`-1.5970 ms (-13.28%)` / `-1.6350 ms (-12.42%)`**）。

### 5.9 第 16 开关晋升（`HERD_ROCM_U8_FW256_SN8=1`，单 CTA 拆分为 8 CTA × split-K=8）

- **`HERD_ROCM_U8_FW256_SN8=0/1` 四臂 ABBA 配对 A/B（`.71:/tmp/fw256_sn8_ab_results.json`，叠加于 15 开关最优栈，含 `HERD_ROCM_U8_FW_N8_SK4=1` 与 `HERD_ROCM_DENSE_PQ256_NPAD4608=1`）**：
  - 改动（`imma_repack.hip`, 备份 `/tmp/bak_fw256_sn8/imma_repack.hip`）：针对 `imma_u8_c64_fw256_inline_q2048_rN_kernel<4>`（`imma_repack.hip:14016-14047`, dispatch `:17455-17500`）在 `n_pad==64` 时仅用 `<<<1, 256>>>` 单 CTA 串行计算 64 输出通道 × 4 行（600 次调用，A1/A2/A3 均 `0.438–0.497 ms/beat, avg 14.6–16.6 µs`），新增 0-ULP `imma_u8_c64_fw256_inline_q2048_r4_sn8_sk8_kernel`（`grid_x = n_pad/8 = 8 CTA`, `block=256`, 8-way split-K，全 SMEM `sx[4*512]` 消除 4-pass K-quarter 换页屏障，保持相同量化逻辑与 `uint32_t` 整数 `dp4a` 累加顺序），受默认 OFF + fail-closed 开关 `HERD_ROCM_U8_FW256_SN8` 控制。
  - 四臂实测（`rc=0`, `capture_ok=12`, `beats=20`, `accept=17/40 (42.5%)`, `toks_exact_equal=true`）：
    - `ctrl_r1`: `avg_beat_ms=11.524`, `draft_ms=0.801`, `verify_ms=10.427`, `commit_ms=0.296`。
    - `sn_r1`: `avg_beat_ms=11.250`, `draft_ms=0.803`, `verify_ms=10.136`, `commit_ms=0.310`。
    - `sn_r2`: `avg_beat_ms=11.218`, `draft_ms=0.792`, `verify_ms=10.130`, `commit_ms=0.296`。
    - `ctrl_r2`: `avg_beat_ms=11.494`, `draft_ms=0.797`, `verify_ms=10.405`, `commit_ms=0.292`。
  - 均值与净收益：`ctrl` 均值 `verify_ms=10.4160 ms / avg_beat_ms=11.5090 ms`；`sn` 均值 `verify_ms=10.1330 ms / avg_beat_ms=11.2340 ms`。净收益 `verify_ms` **`-0.2830 ms (-2.72%)`**、`avg_beat_ms` **`-0.2750 ms (-2.39%)`**，两臂区间完全不重叠（`10.130–10.136` vs `10.405–10.427`），正式晋升为 **第 16 开关**（代码内保持默认 OFF + fail-closed）。
  - **16 开关栈达成率**：稳态 `verify_ms=10.1330 ms / avg_beat_ms=11.2340 ms`；`1-CTA 4-row fp16 线性`（`10.348 ms`）**`102.12%`**（已反超），`2-row × 2`（`10.551 ms`）**`104.13%`**（已反超），严格 `optimistic`（`7.488 ms`）**`73.90%`**（距 80% 门限 `<= 9.360 ms` 差 **`-0.7730 ms`**；相对最初基线 `verify=12.023 ms / avg_beat=13.166 ms` 累计 **`-1.8900 ms (-15.72%)` / `-1.9320 ms (-14.67%)`**）。
- **中性/负收益与分支核查记录（均保持默认 OFF）**：
  - **`HERD_ROCM_U8_FW_N4_SK4=0/1`**（`imma_u8_c64_fw_r4_sk4_n4_kernel`, `block=64, grid_x=n_pad/4, n_pad<=256`，叠加于 15 开关栈，备份 `/tmp/bak_u8_fw_n4/`）：R1 验证 `R1_TOKS_EQ=True`，`ctrl_r1` `10.375 ms / 11.474 ms` vs `n4_r1` `10.376 ms / 11.482 ms`（`+0.001 ms / +0.01%`），性能完全中性（额外 `x_u32` 读取抵消 CTA 翻倍），已早停并保持默认 OFF。
  - **`HERD_ROCM_GR_FINISH_UP_PF` / `P1_PF_UP` 分支核查**（`scout-21` 源码逐行确认）：预取点位于 `imma_repack.hip:7065-7075`（`if constexpr (P1_PF_UP && R == 4 && P1_PAR4 && !IS_U4_UP)`），消费点 `:7337-7341`（`else` 对应 `!(P2_PF4 && R == 4)` 而非 `R != 4`），分派点 `:15929` 直接发射 `<4, false, false, true, false, true>`。因此此前 `+0.0520 ms` 回归并非死代码所致，而是 `w_up_pf0` 跨 2 次 `__syncthreads()` 驻留拉长 VGPR 生命周期导致的真实负收益，保持默认 OFF。
  - **`HERD_ROCM_ROUTER_R4_SN=0/1`**（`imma_u8_router_shgate_fast_rN_kernel<true,4,true,true>`, `64 CTA × 16-way split-K`, 叠加于 16 开关栈，备份 `/tmp/bak_router_sn/`）：R1 验证 `R1_TOKS_EQ=True`，`ctrl_r1` `10.097 ms / 11.233 ms` vs `rsn_r1` `10.125 ms / 11.273 ms`（`+0.028 ms / +0.28%`）；`64 CTA` 将 Phase-1 重复 FP32 量化与 `atomicAdd(&d_done_cnt)` 争用翻倍，抵消 Phase-2 计算压缩，已早停并保持默认 OFF。

### 5.10 第 17 开关晋升（`HERD_ROCM_U4_PQ256_FS_OPT=1`，`__shfl_xor_sync` 去 SMEM reduce4 与消减屏障）

- **`HERD_ROCM_U4_PQ256_FS_OPT=0/1` 四臂 ABBA 配对 A/B（`.71:/tmp/u4_pq256_opt_ab_results.json`，叠加于 16 开关最优栈，含 `HERD_ROCM_U8_FW256_SN8=1`）**：
  - 改动（`imma_u4_experts.hip`, 备份 `/tmp/bak_u4_pq256_opt/imma_u4_experts.hip`）：针对 `imma_u4_c64_prequant_256cta_r4_fullsmem_kernel` 新增 0-ULP `imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel`，采用独立 `sr_a[4][32]`（512B）与 warp `__shfl_xor_sync(1/2)`，消除 `u4_reduce4_u32_pair_smem` 及 `:19910` 屏障，使全核仅剩 2 个 `__syncthreads()`，受默认 OFF + fail-closed 开关 `HERD_ROCM_U4_PQ256_FS_OPT` 控制。
  - 四臂实测（`rc=0`, `capture_ok=12`, `beats=20`, `accept=17/40 (42.5%)`, `toks_exact_equal=true`）：
    - `ctrl_r1`: `avg_beat_ms=11.208`, `draft_ms=0.796`, `verify_ms=10.124`, `commit_ms=0.288`。
    - `opt_r1`: `avg_beat_ms=11.199`, `draft_ms=0.799`, `verify_ms=10.094`, `commit_ms=0.306`。
    - `opt_r2`: `avg_beat_ms=11.179`, `draft_ms=0.792`, `verify_ms=10.085`, `commit_ms=0.302`。
    - `ctrl_r2`: `avg_beat_ms=11.251`, `draft_ms=0.818`, `verify_ms=10.126`, `commit_ms=0.306`。
  - 均值与净收益：`ctrl` 均值 `verify_ms=10.1250 ms`（`[10.124, 10.126]`）/ `avg_beat_ms=11.2295 ms`（`[11.208, 11.251]`）；`opt` 均值 **`verify_ms=10.0895 ms`**（`[10.085, 10.094]`）/ **`avg_beat_ms=11.1890 ms`**（`[11.179, 11.199]`）。净收益 `verify_ms` **`-0.0355 ms (-0.35%)`**、`avg_beat_ms` **`-0.0405 ms (-0.36%)`**，两臂区间均完全不重叠，正式晋升为 **第 17 开关**（代码内保持默认 OFF + fail-closed）。
  - **17 开关栈达成率**：稳态 `verify_ms=10.0895 ms / avg_beat_ms=11.1890 ms`；`1-CTA 4-row fp16 线性`（`10.348 ms`）**`102.56%`**，`2-row × 2`（`10.551 ms`）**`104.57%`**，严格 `optimistic`（`7.488 ms`）**`74.22%`**（距 80% 门限 `<= 9.360 ms` 差 **`-0.7295 ms`**；相对最初基线 `verify=12.023 ms / avg_beat=13.166 ms` 累计 **`-1.9335 ms (-16.08%)` / `-1.9770 ms (-15.02%)`**）。
  - **可推广结论**：本轮实证 `__shfl_xor_sync` 替代 SMEM `reduce4` 并消减 `__syncthreads()` 在 `gfx1030` 上能稳定兑现 0-ULP 正收益，下一步优先批量排查 `imma_repack.hip` 中的 `imma_reduce4_u32_pair_smem` 热点核（`#5 imma_gr_down_prequant_rN_kernel` 与 `#1 imma_gr_finish_up_128cta_rN_kernel` 等）。

### 5.11 第 18 开关晋升（`HERD_ROCM_MOE_GU_R4_SPLITSP=1`，拆分 `sp_g`/`sp_u` 消除两个 WAR 屏障）

- **`HERD_ROCM_MOE_GU_R4_SPLITSP=0/1` 四臂 ABBA 配对 A/B（`.71:/tmp/gu_splitsp_ab_results.json`，叠加于 17 开关最优栈，含 `HERD_ROCM_U4_PQ256_FS_OPT=1`）**：
  - 改动（`imma_u4_experts.hip`, 备份 `/tmp/bak_gu_splitsp/imma_u4_experts.hip`, 补丁脚本 `.71:/tmp/patch_gu_splitsp.py`）：`u4_reduce4_u32_pair_smem` 在 HIP 端纯使用 `__shfl_xor_sync(0xffffffffu, ..., 1/2)` 不触碰 SMEM。在 `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel` 中将 `sp_g`/`sp_u` 拆出 `sm` union（新增 `sp_g_sep`/`sp_u_sep`），跳过 `:6177` 与 `:6247` 两个 WAR `__syncthreads()`，受默认 OFF + fail-closed 开关 `HERD_ROCM_MOE_GU_R4_SPLITSP` 控制。
  - 四臂实测（`rc=0`, `capture_ok=12`, `beats=20`, `accept=17/40 (42.5%)`, `toks_exact_equal=true`）：
    - `ctrl_r1`: `avg_beat_ms=11.239`, `draft_ms=0.809`, `verify_ms=10.129`, `commit_ms=0.301`。
    - `opt_r1`: `avg_beat_ms=11.192`, `draft_ms=0.800`, `verify_ms=10.090`, `commit_ms=0.302`。
    - `opt_r2`: `avg_beat_ms=11.167`, `draft_ms=0.795`, `verify_ms=10.087`, `commit_ms=0.285`。
    - `ctrl_r2`: `avg_beat_ms=11.233`, `draft_ms=0.805`, `verify_ms=10.124`, `commit_ms=0.303`。
  - 均值与净收益：`ctrl` 均值 `verify_ms=10.1265 ms`（`[10.124, 10.129]`）/ `avg_beat_ms=11.2360 ms`（`[11.233, 11.239]`）；`opt` 均值 **`verify_ms=10.0885 ms`**（`[10.087, 10.090]`）/ **`avg_beat_ms=11.1795 ms`**（`[11.167, 11.192]`）。净收益 `verify_ms` **`-0.0380 ms (-0.38%)`**、`avg_beat_ms` **`-0.0565 ms (-0.50%)`**，两臂区间完全不重叠，正式晋升为 **第 18 开关**（代码内保持默认 OFF + fail-closed）。
  - **18 开关栈达成率**：稳态 `verify_ms=10.0885 ms / avg_beat_ms=11.1795 ms`；相对严格 `optimistic` 屋顶（`7.488 ms`）达成率 **`74.22%`**（距 80% 门限 `<= 9.360 ms` 差 **`-0.7285 ms`**；相对最初基线 `verify=12.023 ms / avg_beat=13.166 ms` 累计 **`-1.9345 ms (-16.09%)` / `-1.9865 ms (-15.09%)`**）。
- **中性开关记录（均保持默认 OFF）**：
  - **`HERD_ROCM_GR_FINISH_UP_SPLITBUF=0/1`**（`.71:/tmp/splitbuf_ab_results.json`，基于 17 开关栈）：`ctrl` 均值 `10.0925 ms / 11.1895 ms` vs `opt` 均值 `10.0835 ms / 11.1900 ms`（`verify_ms -0.0090 ms`, `avg_beat_ms +0.0005 ms`），噪声级微弱收益，暂不晋升。
  - **`HERD_ROCM_GR_DOWN_SPLITSM=0/1`**（`.71:/tmp/splitsm_ab_results.json`，基于 17 开关栈）：`ctrl` 均值 `10.1100 ms / 11.2035 ms` vs `opt` 均值 `10.1015 ms / 11.1950 ms`（`verify_ms -0.0085 ms`，区间重叠），中性，暂不晋升。

### 5.12 第 19 开关晋升（`HERD_ROCM_ATTN_VALUE_SPLIT=3`，Dobby 无侵入 hook `strata::poly::attend`，严格 0-ULP 拆分）

- **`HERD_ROCM_ATTN_VALUE_SPLIT=0/3` 四臂 ABBA 配对 A/B（`.71:/tmp/avs_mode3_ab_results.json`，叠加于 18 开关最优栈，含 `HERD_ROCM_MOE_GU_R4_SPLITSP=1`）**：
  - 改动（`features/grouped-moe/src/musa_sym_tp3.hip` + `seams.cpp` Dobby hook，`third_party/upstream` 零修改，默认 `OFF` + fail-closed）：
    - `herd_attn_score_d256_0ulp_kernel`：对齐 upstream `SCORE_VALUES=4` lane 布局（`4*lane` 与 `128+4*lane`）及 `__shfl_down_sync(16/8/4/2/1)` 归约序。
    - `herd_attn_softmax_d256_0ulp_kernel`：对齐 upstream `block_max` / `block_sum` 的顺序 `for k=0..7` 归约。
    - `herd_attn_value_s32_split_0ulp_kernel` + `herd_attn_value_join32_0ulp_kernel`：将 `VALUE_SHARES=32` 拆给 `8` 个 CTA（每 CTA `4` share × `32` dim = `128` 线程，零 SMEM、零 `__syncthreads()`），保留 `j = s, s+32, ...` 累加序与 `k = 0..31` 顺序 join；`kAvsMaxParts=32`（每卡预分配 `2,097,152 B`）。
  - 四臂实测（`rc=0`, `capture_ok=12`, `beats=20+2`, `accept=17/40 (42.5%)`, `toks_exact_equal=true`）：
    - `ctrl_r1`: `avg_beat_ms=11.185`, `draft_ms=0.808`, `verify_ms=10.082`, `commit_ms=0.295`, `tail=9.366/8.569`, `wall_ms=2347.42`。
    - `m3_r1`: `avg_beat_ms=11.136`, `draft_ms=0.796`, `verify_ms=10.040`, `commit_ms=0.300`, `tail=9.262/8.501`, `wall_ms=2377.47`（三卡命中 `[avs] ACTIVE`，`R1_TOKS_EQ=True`）。
    - `m3_r2`: `avg_beat_ms=11.084`, `draft_ms=0.797`, `verify_ms=10.008`, `commit_ms=0.279`, `tail=9.228/8.468`, `wall_ms=2356.30`。
    - `ctrl_r2`: `avg_beat_ms=11.251`, `draft_ms=0.816`, `verify_ms=10.125`, `commit_ms=0.311`, `tail=9.376/8.542`, `wall_ms=2345.83`。
  - 均值与净收益：`ctrl` 均值 `verify_ms=10.1035 ms`（`[10.082, 10.125]`）/ `avg_beat_ms=11.2180 ms`（`[11.185, 11.251]`）；`m3` 均值 **`verify_ms=10.0240 ms`**（`[10.008, 10.040]`）/ **`avg_beat_ms=11.1100 ms`**（`[11.084, 11.136]`）。净收益 `verify_ms` **`-0.0795 ms (-0.79%)`**、`avg_beat_ms` **`-0.1080 ms (-0.96%)`**，两臂区间完全不重叠。
  - **19 开关栈达成率**：稳态 `verify_ms=10.0240 ms / avg_beat_ms=11.1100 ms`；相对严格 `optimistic` 屋顶（`7.488 ms`）达成率 **`74.70%`**（距 80% 门限 `<= 9.360 ms` 差 **`-0.6640 ms`**；相对最初基线 `12.023 / 13.166 ms` 累计 **`-1.9990 ms (-16.63%)` / `-2.0560 ms (-15.62%)`**）。
- **已排除模式记录（均不晋升）**：
  - `HERD_ROCM_ATTN_VALUE_SPLIT=1`（非 0-ULP split-K `parts=8`）：单拍 `verify_ms=9.783 ms`，但 `accept` 降至 `14/40`、`R1_TOKS_EQ=False`、`wall_ms 2347.25->2377.91`。
  - `HERD_ROCM_ATTN_VALUE_SPLIT=2`（`d8×s32` + 非对齐 score/softmax）：`m2_r1` `verify_ms=10.017 ms`、`accept=12/44 (27.3%)`、`R1_TOKS_EQ=False`，已早停。
  - 勘误：`.71:/tmp/avs_kl_*.f32` 两文件 md5 完全相同（`e08bd912e38f1b2191bacf9e74774c9e`），此前 `run_avs_kl.py` 的 `max_abs=0.0` 为假象，不再引用。

### 5.13 第 19 开关升级（`HERD_ROCM_ATTN_VALUE_SPLIT=4`，严格 0-ULP head 拆分 + 4-deep 展开 MLP）

- **`HERD_ROCM_ATTN_VALUE_SPLIT=3/4` 四臂 ABBA 配对 A/B（`.71:/tmp/avs_mode4_ab_results.json`，叠加于 18 开关最优栈，含 `HERD_ROCM_MOE_GU_R4_SPLITSP=1`）**：
  - 改动（`features/grouped-moe/src/musa_sym_tp3.hip`，`herd_attn_value_s32_hsplit_u4_0ulp_kernel<HP>`，`third_party/upstream` 零修改，默认 `OFF` + fail-closed）：
    - 沿用 `AVS=3` 的 0-ULP `score` / `softmax` / `join32` 核与 `VALUE_SHARES=32` 拆 `8` CTA 布局。
    - 将 `per` 个 query head 按 `HP=3/2/1` 拆分进 `blockIdx.x`（`dev=0/2` 上 `per=6, HP=3`，grid 从 `64` 增至 `128` CTAs，覆盖 RX 6800 60 CU 两波并发）。
    - 内层循环改为 `j += 128` 四路展开（预取 `v0/v1/v2/v3` 与 `s0/s1/s2/s3` 提升 MLP），严格保持 `j = s, s+32, s+64, s+96` 的 FP32 累加序（0-ULP）。
  - 四臂实测（`rc=0`, `capture_ok=12`, `beats=20+2`, `accept=17/40 (42.5%)`, `r1_toks_equal=true`, `toks_exact_equal=true`）：
    - `m3_r1`: `avg_beat_ms=11.105`, `draft_ms=0.796`, `verify_ms=10.004`, `commit_ms=0.305`, `tail=9.268/8.465`, `wall_ms=2366.77`。
    - `m4_r1`: `avg_beat_ms=10.743`, `draft_ms=0.769`, `verify_ms=9.665`, `commit_ms=0.309`, `tail=9.063/8.333`, `wall_ms=2294.82`。
    - `m4_r2`: `avg_beat_ms=10.714`, `draft_ms=0.760`, `verify_ms=9.648`, `commit_ms=0.306`, `tail=9.092/8.336`, `wall_ms=2351.77`。
    - `m3_r2`: `avg_beat_ms=11.175`, `draft_ms=0.794`, `verify_ms=10.007`, `commit_ms=0.374`, `tail=9.302/8.468`, `wall_ms=2366.41`。
  - 均值与净收益：`m3` 均值 `verify_ms=10.0055 ms`（`[10.004, 10.007]`）/ `avg_beat_ms=11.1400 ms`（`[11.105, 11.175]`）/ `wall_ms=2366.59 ms`；`m4` 均值 **`verify_ms=9.6565 ms`**（`[9.648, 9.665]`）/ **`avg_beat_ms=10.7285 ms`**（`[10.714, 10.743]`）/ **`wall_ms=2323.30 ms`**。
    - 相对 `AVS=3` 净收益：`verify_ms` **`-0.3490 ms (-3.49%)`**、`avg_beat_ms` **`-0.4115 ms (-3.69%)`**、`wall_ms` **`-43.30 ms (-1.83%)`**，两臂区间完全不重叠，且严格 0-ULP（比非 0-ULP `AVS=1` 的 `9.783 ms` 更快）。
  - **19 开关栈达成率（升级 `AVS=4`）**：稳态 `verify_ms=9.6565 ms / avg_beat_ms=10.7285 ms`；相对严格 `optimistic` 屋顶（`7.488 ms`）达成率 **`77.54%`**（距 80% 门限 `<= 9.360 ms` 仅差 **`-0.2965 ms`**；相对最初基线 `12.023 / 13.166 ms` 累计 **`-2.3665 ms (-19.68%)` / `-2.4375 ms (-18.51%)`**）。

### 5.14 `AVS=5..8` 筛选、`HERD_ROCM_ATTN_SCORE_SM_OPT=1` 组合新纪录与 TP3 三卡负载均衡剖析

- **`AVS=5..8` 严格 0-ULP 快速筛选（`.71:/tmp/avs_mode56_screen_results.json`, `/tmp/avs_mode78_screen_results.json`，均 `TOKS_EQ_M4=True`, `accept=17/40`, `capture_ok=12`）**：
  - `AVS=5`（`HP=1`, 4-deep）：`verify_ms=9.736 ms` / `avg_beat_ms=10.800 ms`（相对 `AVS=4` `+0.0795 ms`，因失去 `vcache` head 复用）。
  - `AVS=6`（`HP=1`, 8-deep）：`verify_ms=9.759 ms` / `avg_beat_ms=10.838 ms`（`+0.1025 ms`）。
  - `AVS=7`（`HP=6/2`, `16×2s`, `64T`, 4-deep）：`verify_ms=9.670 ms` / `avg_beat_ms=10.733 ms`（`+0.0135 ms`，打平略慢）。
  - `AVS=8`（`HP=6/2`, `32×1s`, `32T`, 4-deep）：`verify_ms=9.672 ms` / `avg_beat_ms=10.736 ms`（`+0.0155 ms`，打平略慢）。
  - 结论：`AVS=4` 维持 0-ULP `value` 核最优。
- **`HERD_ROCM_ATTN_SCORE_SM_OPT=1` + GR 双开关组合刷新单点最优（`.71:/tmp/scsm_screen_results.json`，均 `TOKS_EQ_M4=True`, `accept=17/40`, `capture_ok=12`）**：
  - `scsm_r1`（`AVS=4` + `SCORE_SM_OPT=1`）：`verify_ms=9.661 ms` / `avg_beat_ms=10.725 ms` / `wall_ms=2326.63 ms`。
  - **`scsm_gr_r1`**（`+ GR_FINISH_UP_SPLITBUF=1 + GR_DOWN_SPLITSM=1`）：**`verify_ms=9.640 ms` / `avg_beat_ms=10.683 ms` / `wall_ms=2324.73 ms`**；相对严格 `optimistic` 屋顶（`7.488 ms`）达成率 **`77.68%`**（距 80% 门限 `<= 9.360 ms` 仅差 **`-0.280 ms`**）。
- **TP3 三卡全局对齐窗口（`prof_r4_avs3` 最后 150ms）负载均衡剖析**：
  - `Agent 1 (dev=0)`：`total=77.54 ms`, `allreduce=38.65 ms`, `compute=38.89 ms`, `prequant_256cta_r4=127`, `fw_rN<256,true,4>=75` (`7.29 us`)。
  - `Agent 2 (dev=1)`：`total=67.01 ms`, `allreduce=28.85 ms`, `compute=38.16 ms`, `prequant_256cta_r4=127`, `fw_rN<256,true,4>=75` (`7.35 us`)。
  - `Agent 3 (dev=2)`：`total=52.81 ms`, `allreduce=3.48 ms`, **`compute=49.34 ms`（+28% 木桶短板）**, **`prequant_256cta_r4=202`** (`grid_x=147456` 占 75 次 vs `dev=0/1` 的 `122880`), `fw_rN<256,true,4>=0`。
  - 根因：`rank 2` 同时承担更多 GDN（`v_heads=12, d_inner=1536, conv_dim=3072`）与 QSA（`qsa_n_head=6, wo_n_in=1536`），且 `1536` 恰好是 `512` 的倍数而命中 `HERD_ROCM_DENSE_256CTA_R4_N512=1`。
- **已排除零重建尝试（`.71:/tmp/sb_skip_screen_results.json`）**：
  - `sb2_skip`（`SHARED_BAL=2` + `SKIP_DEAD_SHARED=1`）：`verify_ms=9.675 ms` / `avg_beat_ms=10.755 ms` / `accept=17/40`。
  - `sb0_skip`（`SHARED_BAL=0` + `SKIP_DEAD_SHARED=1`）：`verify_ms=9.759 ms` / `avg_beat_ms=10.810 ms` / `accept=16/40`。

### 5.15 `SCORE_SM_OPT + GR_FINISH_UP_SPLITBUF + GR_DOWN_SPLITSM` 三开关捆绑（bundle）四臂 ABBA

- **四臂 ABBA 配对 A/B（`.71:/tmp/scsm_gr_ab_results.json`，叠加于 19 开关最优栈 `AVS=4`）**：
  - 改动性质：此为 `HERD_ROCM_ATTN_SCORE_SM_OPT=1`、`HERD_ROCM_GR_FINISH_UP_SPLITBUF=1`、`HERD_ROCM_GR_DOWN_SPLITSM=1` 的**三开关捆绑（bundle）增益**（此前单开关筛选中 `SCORE_SM_OPT` 单独 `9.661 ms` ≈ 基线 `9.6565 ms`、`SPLITBUF` `-0.009 ms`、`SPLITSM` 区间重叠，均属噪声级）；三开关各自保持默认 `OFF` + fail-closed。
  - 四臂实测（`rc=0`, `capture_ok=12`, `beats=20+2`, `accept=17/40 (42.5%)`, `toks_exact_equal=true`）：
    - `ctrl_r1`: `verify_ms=9.663`, `avg_beat_ms=10.708`, `commit_ms=0.290`, `tail=9.088/8.357`, `wall_ms=2336.50`。
    - `opt_r1`: `verify_ms=9.639`, `avg_beat_ms=10.692`, `commit_ms=0.294`, `tail=9.056/8.311`, `wall_ms=2336.05`。
    - `opt_r2`: **`verify_ms=9.609`**, `avg_beat_ms=10.773`, `commit_ms=0.389`（离群）, `tail=9.078/8.317`, `wall_ms=2343.62`。
    - `ctrl_r2`: `verify_ms=9.685`, `avg_beat_ms=10.760`, `commit_ms=0.308`, `tail=9.107/8.368`, `wall_ms=2337.90`。
  - 均值与净收益：`ctrl` 均值 `verify_ms=9.6740 ms`（`[9.663, 9.685]`）/ `avg_beat_ms=10.7340 ms` / `tail_verify=8.3625 ms`；`opt` 均值 **`verify_ms=9.6240 ms`**（`[9.609, 9.639]`）/ `avg_beat_ms=10.7325 ms`（基本持平，受 `opt_r2` `commit_ms=0.389` 离群拉高）/ **`tail_verify=8.3140 ms`**。
    - 相对 `ctrl` 净收益：`verify_ms` **`-0.0500 ms (-0.52%)`**（区间完全不重叠），`avg_beat_ms` `-0.0015 ms`（基本无变化），`tail_verify` **`-0.0485 ms (-0.58%)`**。
  - **达成率**：稳态 `verify_ms=9.6240 ms`；相对严格 `optimistic` 屋顶（`7.488 ms`）达成率 **`77.81%`**（距 80% 门限 `<= 9.360 ms` 仅差 **`-0.2640 ms`**；相对最初基线 `12.023 ms` 累计 **`-2.3990 ms (-19.95%)`**）。

### 5.16 `R==2` 路径双 0-ULP 优化（`GR_DOWN_R2_FULLSMEM=1` + `GR_FINISH_P1_PAR2=1`）筛选

- **改动（`features/grouped-moe/src/imma_repack.hip`，均默认 `OFF` + fail-closed）**：
  - `HERD_ROCM_GR_DOWN_R2_FULLSMEM=1`：为 `imma_gr_down_prequant_rN_kernel<2, false>` 扩展 `sm.sx` 至 `1024 uint32_t`、`kStride=512`、`kPasses=1`、`uint4` 一次载入 2 行并叠加 `SPLIT_SM`，省去 3 次 `__syncthreads()`。
  - `HERD_ROCM_GR_FINISH_P1_PAR2=1`：为 `imma_gr_finish_up_128cta_rN_kernel<2, false, false>` 增加 `P1_PAR4 && R == 2` 两行并发 prologue 并叠加 `SPLIT_BUF`。
- **三臂快速筛选（`.71:/tmp/r2gr_screen_results.json`，叠加于 `AVS=4 + scsm_gr bundle`，全部 `toks_eq_ref=true`, `capture_ok=12`, `accept=17/40`）**：
  - 基线 `scsm_gr`：`beats=20 verify_ms=9.6240 ms` / `tail_verify_ms=8.3140 ms` / `tail_avg_beat_ms=9.0670 ms`。
  - `r2_down_fs`（仅 `GR_DOWN_R2_FULLSMEM=1`）：`verify_ms=9.692` / `avg_beat_ms=10.766` / **`tail_verify_ms=8.279`（`-0.035 ms`）** / `tail_avg_beat_ms=9.010`。
  - `r2_fin_p2`（仅 `GR_FINISH_P1_PAR2=1`）：`verify_ms=9.658` / `avg_beat_ms=10.714` / **`tail_verify_ms=8.252`（`-0.062 ms`）** / `tail_avg_beat_ms=8.998`。
  - `r2_both`（两开关叠加）：`verify_ms=9.654` / `avg_beat_ms=10.742` / **`tail_verify_ms=8.179`（`-0.135 ms, -1.62%`）** / **`tail_avg_beat_ms=8.942`（`-0.125 ms`）**。
- **结论**：两开关在 `R==2` 纯路径（`beats=2` 仅 2-beat 样本）观测到更低延迟（`8.179 ms` vs 跨轮基线 `8.314 ms`），且本轮未含同轮 `ctrl` 臂，受跨轮漂移（约 `0.02-0.08 ms`）影响，暂不作正式收益结论（仍保持默认 `OFF` + fail-closed，待后续与 `R==4` 新优化组合评估）。

### 5.17 `HERD_ROCM_GDN_SEQS_SPLIT_COLS` 0-ULP 四臂筛选（零侵入 `third_party/upstream`）

- **背景与改动**：从 `prof_r4_avs3` trace 确认 `gdn_state_seqs_kernel<4>` 在 `Agent 3 (dev=2)` 上以 `48` 个 `1024` 线程 block 运行（60 CU 存在闲置，单次 `5.12 us`，末尾 250ms 共 `3.05 ms`）。在 `features/grouped-moe/src/{musa_sym_tp3.hpp,musa_sym_tp3.hip,seams.cpp}` 复用现有 `gdn_state_reg_split_body` 并通过 `seams.cpp` 挂接导出符号 `_ZN6strata4poly21gdn_step_seqs_sigmoidEPfS1_S1_PKfS3_RKNS0_9SeqStatesES3_S3_S1_iiiifPv`，默认 `OFF=0` + fail-closed，`third_party/upstream` 零修改。
- **同轮四臂筛选（`.71:/tmp/gdn_seqs_screen_results.json`，叠加于 `AVS=4 + scsm_gr bundle`，全部 `toks_eq_ref=true`, `capture_ok=12`, `accept=17/40`）**：
  - `gdn_ctrl`（`COLS=0`）：`verify_ms=9.676` / `avg_beat_ms=10.726` / `tail_verify_ms=8.311` / `wall_ms=2321.28`。
  - **`gdn_c16`（`COLS=16`, `512T`）**：**`verify_ms=9.655`（`-0.021 ms`）** / `avg_beat_ms=10.728` / `tail_verify_ms=8.302` / **`wall_ms=2313.98`（`-7.30 ms`）**。
  - `gdn_c8`（`COLS=8`, `256T`）：`verify_ms=9.669`（`-0.007 ms`） / `avg_beat_ms=10.721` / `tail_verify_ms=8.385` / `wall_ms=2338.56`。
  - `gdn_c4`（`COLS=4`, `128T`）：`verify_ms=9.687`（`+0.011 ms`） / `avg_beat_ms=10.735` / `tail_verify_ms=8.407` / `wall_ms=2351.86`。
- **初步结论**：`COLS=16` 为四臂最优且严格 0-ULP，单轮运行下 `-0.021 ms` 与同臂重复噪声（约 `0.030 ms`）同量级，暂按噪声级记录，不作晋升结论，保持默认 `OFF` + fail-closed；下一步聚焦 `sym_tp3_geometry_for_rank` 中 `rank 2` 过载（`GDN 12 + QSA 6 + Shared`）vs `rank 1` 空闲（`GDN 10 + QSA 4 + Shared=0`）的结构性重平衡。

### 5.18 TP3 `rank 2` 减负单因素筛选（`SHARED_BAL=0` 与 `QSA_SWAP_12=1`）

- **单因素三臂筛选（`.71:/tmp/sb0_screen_results.json`，叠加于 `AVS=4 + scsm_gr bundle + GDN_COLS=16`，收尾确认 `No KFD PIDs currently running`）**：
  - `sb2_ctrl`（`SHARED_BAL=2`, `QSA_SWAP_12=0`）：`verify_ms=9.676` / `avg_beat_ms=10.735` / `accept=17/40 (42.5%)` / `capture_ok=12` / `wall_ms=2343.30`。
  - `sb0_c16`（`SHARED_BAL=0`, `QSA_SWAP_12=0`，仅将 Shared Expert 从 `rank 2` 迁至 `rank 1`）：`verify_ms=9.781`（`+0.105 ms`） / `avg_beat_ms=10.871` / `accept=16/40 (40.0%)` / `capture_ok=12` / `wall_ms=2353.33`。
  - `sb2_qswap`（`SHARED_BAL=2`, `QSA_SWAP_12=1`，仅将 QSA 6 头从 `rank 2` 迁至 `rank 1`）：`verify_ms=9.704`（`+0.028 ms`） / `avg_beat_ms=10.766` / `accept=19/40 (47.5%)` / `capture_ok=6`（缺 `beats=2` 尾拍行，仅观测，属分岔样本）/ `wall_ms=2311.92`。 
- **结论**：两变体 `accept` 均与 `ctrl`（`17/40`）分岔（`sb0_c16` 为 `16/40`、`sb2_qswap` 为 `19/40`，非 0-ULP），按项目门禁直接拒绝，且 `sb0_c16` 性能退化 `+0.105 ms`、`sb2_qswap` 缺 `beats=2` 尾拍行仅作观测；均保持默认 `SHARED_BAL=2` / `QSA_SWAP_12=0`。后续转向核查三卡 `cap` 功率墙与 `AVS=4` 下最新 `Agent 3` 算子耗时排行。

### 5.19 22 开关栈（`AVS=4 + scsm_gr bundle`）`rocprofv3` 剖析（`.71:/tmp/prof_r4_22sw/`）

- **三卡对齐最后 150ms 窗口**（对比此前 `prof_r4_avs3`）：
  - `Agent 1 (dev=0)`：`total=75.10 ms`, `ar=38.46 ms`, `compute=36.64 ms`, `launches=5702`。
  - `Agent 2 (dev=1)`：`total=61.31 ms`, `ar=24.95 ms`, `compute=36.36 ms`, `launches=5701`。
  - `Agent 3 (dev=2)`：`total=51.85 ms`, `ar=3.78 ms`, **`compute=48.07 ms`**（仍为木桶短板）, `launches=5712`。
- **`Agent 3` 末尾 250ms 关键变化（`total: 102.30 ms -> 96.07 ms`）**：
  - `sym_tp3_allreduce_perrow_fp16_kernel`：`14.69 ms (33.08 us) -> 8.68 ms (19.38 us)`（`-6.01 ms`）。
  - `herd_attn_value_*`：`5.15 ms (24.51 us) -> 2.74 ms (12.92 us)`（`-2.41 ms`, `-46.8%`）。
  - 当前 Top 非 AR 算子：`imma_gr_finish_up_128cta_rN_kernel<4>` (`7.23 ms`, `11.53 us`)、`imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel` (`7.01 ms`, `11.33 us`)、`imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<4>` (`6.84 ms`, `22.08 us`)、`imma_gr_down_prequant_rN_kernel<4>` (`5.12 ms`, `8.17 us`)、`imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel` (`4.33 ms`, `13.96 us`)、`imma_u8_router_shgate_fast_rN_kernel<true,4>` (`4.11 ms`, `13.26 us`)、`gdn_state_seqs_kernel<4>` (`3.32 ms`, `10.32 us`)、`fast_quant_compact_u8_kernel<false>` (`2.92 ms`, `n=958`, `3.05 us`)、`herd_attn_score_d256_k4_0ulp_kernel<6>` (`2.47 ms`, `11.65 us`, 64 CTAs, `VGPR=64`, `SGPR=128`, `LDS=0`, `Workgroup=256`, `Grid=16384`)。

### 5.20 `HERD_ROCM_ATTN_SCORE_SPLIT` 0-ULP 四臂同轮筛选

- **改动（`features/grouped-moe/src/musa_sym_tp3.hip`，默认 `OFF=0` + fail-closed，`third_party/upstream` 零修改）**：针对 `herd_attn_score_d256_k4_0ulp_kernel<6>`（`VGPR=64`, `64` CTAs）新增 `k4_128T`（mode `1`）、`k2_128T`（mode `2`, `256` CTAs, VGPR 减半）、`k2_256T`（mode `3`, `128` CTAs, VGPR 减半），严格保持累加与归约序（0-ULP）。
- **同轮四臂筛选（`.71:/tmp/scsplit_screen_results.json`，叠加于 `AVS=4 + scsm_gr bundle`，全部 `toks_eq_ref=true`, `capture_ok=12`, `accept=17/40`，收尾 `No KFD PIDs currently running`）**：
  - `sc0`（`k4_256T`, `64` CTAs）：`verify_ms=9.676` / `avg_beat_ms=10.723` / `tail_verify_ms=8.328` / `wall_ms=2351.49`。
  - `sc1`（`k4_128T`, `128` CTAs）：`verify_ms=9.658`（`-0.018 ms`） / `avg_beat_ms=10.736` / `tail_verify_ms=8.311` / `wall_ms=2340.48`。
  - **`sc2`（`k2_128T`, `256` CTAs）**：**`verify_ms=9.643`（`-0.033 ms`）** / **`avg_beat_ms=10.693`（`-0.030 ms`）** / **`tail_verify_ms=8.299`（`-0.029 ms`）** / `wall_ms=2358.28`。
  - `sc3`（`k2_256T`, `128` CTAs）：`verify_ms=9.670`（`-0.006 ms`） / `avg_beat_ms=10.742` / `tail_verify_ms=8.315` / `wall_ms=2356.78`。
- **初步结论**：四臂均为单轮运行且非单调（`sc3` 回弹至 `9.670 ms`），`0.018-0.033 ms` 差值与重复噪声同量级，暂不晋升；已与 `imma_u4_moe_decode_gu` `uint4` 向量化加载合并启动四臂 ABBA（`.71:/tmp/run_gu_sc2_ab.py`）确认。

### 5.21 `gu_vec4` 默认路径核验与 `HERD_ROCM_ATTN_SCORE_SPLIT=2` 四臂 ABBA

- **对照口径说明**：`imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<4, ..., FULL_SMEM=true, SPLIT_SP=true>` 的 `uint4` 128-bit 向量加载（`gu_vec4`）属**无独立开关的默认路径改动**（受 `HERD_ROCM_MOE_GU_R4_FULLSMEM=1` 约束，编译于新二进制中；与旧二进制参考 `/tmp/scsmgr_opt_r1.json` 对比 `toks_eq_ref=true` 验证 0-ULP）。因此本四臂 ABBA（`.71:/tmp/run_gu_sc2_ab.py` → `/tmp/gu_sc2_ab_results.json`）内部仅归因 `HERD_ROCM_ATTN_SCORE_SPLIT` `0 -> 2`。
- **四臂实测（叠加于 22 开关栈，`rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_exact_equal_all=true`，收尾 `No KFD PIDs currently running`）**：
  - `ctrl_r1`（`SCORE_SPLIT=0`）：`verify_ms=9.678` / `avg_beat_ms=10.740` / `tail_verify_ms=8.329` / `wall_ms=2338.81`。
  - `opt_r1`（`SCORE_SPLIT=2`）：`verify_ms=9.633` / `avg_beat_ms=10.687` / `tail_verify_ms=8.339` / `wall_ms=2347.48`。
  - `opt_r2`（`SCORE_SPLIT=2`）：`verify_ms=9.662` / `avg_beat_ms=10.733` / `tail_verify_ms=8.220` / `wall_ms=2347.47`。
  - `ctrl_r2`（`SCORE_SPLIT=0`）：`verify_ms=9.644` / `avg_beat_ms=10.692` / `tail_verify_ms=8.329` / `wall_ms=2349.85`。
- **均值与结论**：
  - `SCORE_SPLIT=2` vs `0`：`ctrl` 均值 `verify_ms=9.6610 ms`（`[9.644, 9.678]`）/ `avg_beat_ms=10.7160 ms` / `tail_verify_ms=8.3290 ms`；`opt` 均值 `verify_ms=9.6475 ms`（`[9.633, 9.662]`）/ `avg_beat_ms=10.7100 ms` / `tail_verify_ms=8.2795 ms`。净差异 `verify_ms=-0.0135 ms (-0.14%)`、`avg_beat_ms=-0.0060 ms`，区间大幅重叠 → 属**噪声级/无稳健收益**，保持 `HERD_ROCM_ATTN_SCORE_SPLIT` 默认 `OFF=0` + fail-closed，不晋升。
  - `gu_vec4`（默认路径）：跨轮相对此前 `scsm_gr` `opt`（`9.6240 ms`, `[9.609, 9.639]`）反而高 `+0.0370 ms`（无正向收益且区间不重叠），已从 `.71:/tmp/bak_gu_vec4.hip` 回滚（`ROLLBACK_OK`），保持默认路径干净。

### 5.22 `HERD_ROCM_U4_PQ256_FS_UNROLL`（`n_in==2048` 多路预取展开）0-ULP 三臂筛选

- **改动（`features/grouped-moe/src/imma_u4_experts.hip`，默认 `OFF=0` + fail-closed，支持 `0/1/2`，`third_party/upstream` 零修改）**：新增独立模板算子 `imma_u4_c64_prequant_256cta_r4_fullsmem_opt_u2048_kernel<MODE>`（`MODE=1` 4 路固定 `uint4` 预取全展开，`MODE=2` 2 路双缓冲展开），保持原版 `__dp4a` 整数累加序（严格 0-ULP）。
- **三臂同轮筛选（`.71:/tmp/pq256_unroll_screen_results.json`，已回滚 `gu_vec4` 后叠加于 22 开关栈，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`，收尾 `No KFD PIDs currently running`）**：
  - `u0_ctrl`（原版 1-deep ping-pong）：`verify_ms=9.657` / `avg_beat_ms=10.717` / `tail_verify_ms=8.398` / `wall_ms=2318.46`。
  - `u1_4way`（`UNROLL=1`）：`verify_ms=9.671`（`+0.014 ms`） / `avg_beat_ms=10.725`（`+0.008 ms`） / `tail_verify_ms=8.336` / `wall_ms=2333.07`。
  - `u2_2way`（`UNROLL=2`）：`verify_ms=9.702`（`+0.045 ms`） / `avg_beat_ms=10.755`（`+0.038 ms`） / `tail_verify_ms=8.575` / `wall_ms=2317.79`。
- **结论**：两个多路预取展开变体均慢于原版 `u0_ctrl`（`+0.014` / `+0.045 ms`），与此前 `P2_PF4`、`UP_PF` 结论一致（ELF `.note` 实测确认：`imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel` 为 `VGPR=34, SGPR=30, LDS=8704 B, private=0`；`u2048_kernel<1>` 与 `<2>` 均为 `VGPR=39 (+5), SGPR=26, LDS=8704 B, private=0`）。保持 `HERD_ROCM_U4_PQ256_FS_UNROLL` 默认 `OFF=0` + fail-closed，不晋升。

### 5.23 `HERD_ROCM_MOE_GU_R4_FS_LV64=2`（突破 `64-VGPR` 悬崖解锁 `4 CTA/CU`）晋升为第 23 开关

- **改动（`features/grouped-moe/src/imma_u4_experts.hip`，默认 `OFF=0` + fail-closed，支持 `0/1/2`，`third_party/upstream` 零修改）**：针对 `Agent 3` Top-3 非 AR 热点 `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<4, ..., FULL_SMEM=true, SPLIT_SP=true>`（ELF 原核 `VGPR=78 / 85`, 仅 2 CTA/CU），新增独立核 `imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<HAS_SHARED, PREFETCH>`：移除 `INLINE_TOP8` 死分支和 `R==4` 冗余外层 `off` 循环，将 `eid/d_sub/t_sub/m_sub` 下沉到 `s_ti[0..3]` 供 epilogue 重读（零额外 barrier，严格 0-ULP）。
- **ELF `.note` 实测（`gfx1030`, `LDS=9344 B`, `private=0`）**：
  - 原核（`LV64=0`）：`HAS_SHARED=true` `VGPR=78, SGPR=71`；`HAS_SHARED=false` `VGPR=85, SGPR=34`。
  - `LV64=1`（`PREFETCH=true`）：`HAS_SHARED=true` `VGPR=68, SGPR=50`；`HAS_SHARED=false` `VGPR=68, SGPR=32`（仍 `> 64`）。
  - `LV64=2`（`PREFETCH=false`）：`HAS_SHARED=true` **`VGPR=59, SGPR=51`**；`HAS_SHARED=false` **`VGPR=59, SGPR=32`**（跌破 `64-VGPR` 悬崖，解锁 `4 CTA/CU`）。
- **三臂同轮筛选（`.71:/tmp/gu_lv64_screen_results.json`，全部 `rc=0`, `capture_ok=12`, `accept=17/40`, `toks_eq_ref=true`）**：
  - `lv0_ctrl`（`0`）：`verify_ms=9.651` / `avg_beat_ms=10.736` / `tail_verify_ms=8.293` / `wall_ms=2342.73`。
  - `lv1_pf68`（`1`）：`verify_ms=9.686`（`+0.035`） / `avg_beat_ms=10.765`（`+0.029`） / `tail_verify_ms=8.331` / `wall_ms=2343.29`。
  - `lv2_59v`（`2`）：**`verify_ms=9.622`（`-0.029`）** / **`avg_beat_ms=10.686`（`-0.050`）** / `tail_verify_ms=8.310` / `wall_ms=2349.68`。
- **四臂 ABBA 确认（`.71:/tmp/gu_lv64_abba_results.json`，全部 `rc=0`, `capture_ok=12`, `accept=17/40`, `toks_eq_ref=true`）**：
  - `ctrl_r1`（`0`）：`verify_ms=9.647` / `avg_beat_ms=10.697` / `tail_verify_ms=8.321` / `wall_ms=2329.41`。
  - `opt_r1`（`2`）：**`verify_ms=9.618`** / **`avg_beat_ms=10.657`** / `tail_verify_ms=8.337` / `wall_ms=2353.13`。
  - `opt_r2`（`2`）：**`verify_ms=9.617`** / **`avg_beat_ms=10.683`** / `tail_verify_ms=8.332` / `wall_ms=2360.66`。
  - `ctrl_r2`（`0`）：`verify_ms=9.648` / `avg_beat_ms=10.703` / `tail_verify_ms=8.439` / `wall_ms=2394.92`。
- **结论**：`ctrl` 均值 `verify_ms=9.6475 ms`（`[9.647, 9.648]`）/ `avg_beat_ms=10.7000 ms`（`[10.697, 10.703]`）vs `opt` 均值 **`verify_ms=9.6175 ms`**（`[9.617, 9.618]`）/ **`avg_beat_ms=10.6700 ms`**（`[10.657, 10.683]`）。净变化 `verify_ms=-0.0300 ms (-0.31%)`、`avg_beat_ms=-0.0300 ms (-0.28%)`，区间完全不重叠 → **晋升为第 23 开关**（代码内仍保持默认 `OFF=0` + fail-closed）。最新达成率：`7.488 / 9.6175 = 77.86%`，距 `<= 9.360 ms` 差 **`-0.2575 ms`**。

### 5.24 `HERD_ROCM_MOE_DOWN_R4_LV64=1`（突破 `down_fw256` `70-VGPR` 悬崖解锁 `4 CTA/CU`）双轮 ABBA 确认（纳入第 24 开关）

- **改动（`features/grouped-moe/src/imma_u4_experts.hip`，默认 `OFF=0` + fail-closed，支持 `0/1/2`，`third_party/upstream` 零修改）**：针对 `Agent 3` Top-5 非 AR 热点 `imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<4, ..., PAR_Q4=true>`（ELF 原核 `HAS_SHARED=true/false` 为 `VGPR=62/70`，且 `__launch_bounds__(256, 3)` 限制 occupancy），新增独立核 `imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<HAS_SHARED, PREFETCH>`（`__launch_bounds__(256, 4)`）：移除 `R==4` 冗余外层 `off` 循环，将 `eid/d_sub/m_sub` 下沉到 `route.ep` 供 epilogue 重读（零额外 barrier，严格 0-ULP）。
- **ELF `.note` 实测（`gfx1030`, `LDS=2240 B`, `private=0`）**：
  - 原核（`DOWN_LV64=0`）：`HAS_SHARED=true` `VGPR=62, SGPR=54`；`HAS_SHARED=false` `VGPR=70, SGPR=30`。
  - `DOWN_LV64=1`（`PREFETCH=true`）：`HAS_SHARED=true` **`VGPR=55, SGPR=48`**；`HAS_SHARED=false` **`VGPR=52, SGPR=30`**（保留 2-deep ping-pong 且解锁 `4 CTA/CU`）。
  - `DOWN_LV64=2`（`PREFETCH=false`）：`HAS_SHARED=true` `VGPR=54, SGPR=48`；`HAS_SHARED=false` `VGPR=52, SGPR=30`。
- **三臂同轮筛选（`.71:/tmp/down_lv64_screen_results.json`，叠加第 23 开关，全部 `rc=0`, `capture_ok=12`, `accept=17/40`, `toks_eq_ref=true`）**：
  - `d0_ctrl`（`0`）：`verify_ms=9.649` / `avg_beat_ms=10.712` / `tail_verify_ms=8.398` / `wall_ms=2339.69`。
  - `d1_pf52`（`1`）：**`verify_ms=9.610`（`-0.039`）** / `avg_beat_ms=10.754` / `tail_verify_ms=8.314` / `wall_ms=2317.01`。
  - `d2_52`（`2`）：`verify_ms=9.652`（`+0.003`） / `avg_beat_ms=10.808` / `tail_verify_ms=8.320` / `wall_ms=2332.16`。
- **四臂 ABBA 确认（`.71:/tmp/down_lv64_abba_results.json`，全部 `rc=0`, `capture_ok=12`, `accept=17/40`, `toks_eq_ref=true`）**：
  - `ctrl_r1`（`0`）：`verify_ms=9.665` / `avg_beat_ms=10.733` / `tail_verify_ms=8.309` / `wall_ms=2361.75`。
  - `opt_r1`（`1`）：`verify_ms=9.662` / `avg_beat_ms=10.728` / `tail_verify_ms=8.348` / `wall_ms=2359.26`。
  - `opt_r2`（`1`）：**`verify_ms=9.616`** / **`avg_beat_ms=10.669`** / `tail_verify_ms=8.324` / `wall_ms=2331.72`。
  - `ctrl_r2`（`0`）：`verify_ms=9.671` / `avg_beat_ms=10.773` / `tail_verify_ms=8.344` / `wall_ms=2355.64`。
- **结论**：`ctrl` 均值 `verify_ms=9.6680 ms`（`[9.665, 9.671]`）/ `avg_beat_ms=10.7530 ms`（`[10.733, 10.773]`）vs `opt` 均值 **`verify_ms=9.6390 ms`**（`[9.616, 9.662]`）/ **`avg_beat_ms=10.6985 ms`**（`[10.669, 10.728]`）。净变化 `verify_ms=-0.0290 ms (-0.30%)`、`avg_beat_ms=-0.0545 ms (-0.51%)`；**但需审慎注明**：`opt_r1 (9.662)` 与 `ctrl_r1 (9.665)` 仅差 `0.003 ms`，且本轮 `ctrl` 均值 `9.6680 ms` 较上轮 `§5.23 opt`（`9.6175 ms`）存在 `+0.0505 ms` 跨轮漂移，两轮合计 **8 臂**（`/tmp/down_lv64_abba_results.json` + `/tmp/down_lv64_abba2_results.json`，全部 `rc=0`, `capture_ok=12`, `accept=17/40`, `toks_eq_ref=true`）：
  - **第二轮 ABBA**：`ctrl_r1=9.666 / 10.750 (tail=8.323)`, `opt_r1=9.648 / 10.714 (tail=8.311)`, `opt_r2=9.618 / 10.662 (tail=8.257)`, `ctrl_r2=9.646 / 10.700 (tail=8.278)` → `ctrl` 均值 `9.6560 / 10.7250 ms` vs `opt` 均值 `9.6330 / 10.6880 ms`（`verify -0.0230 ms / -0.24%`, `avg_beat -0.0370 ms / -0.35%`）。
  - **8 臂合并**：`ctrl` `[9.646, 9.665, 9.666, 9.671]` 均值 **`9.6620 ms`**（`avg_beat 10.7390 ms`）vs `opt` `[9.616, 9.618, 9.648, 9.662]` 均值 **`9.6360 ms`**（`avg_beat 10.6933 ms`）→ 两轮均值同向净收益 `verify_ms=-0.0260 ms (-0.27%)`、`avg_beat_ms=-0.0458 ms (-0.43%)`（单臂区间存在轻微重叠 `[9.646..9.662]`），谨慎纳入 **24 开关栈**（代码内仍保持默认 `OFF=0` + fail-closed）。

### 5.25 跨卡失衡诊断、`auto` vs `high` 功耗策略、`ROUTER_R4_OPT` 与 `TP3_SHARED_BAL=3` 排除

- **跨卡 `rocprofv3` 算子级失衡诊断（`.71:/tmp/prof_r4_22sw/r4_kernel_trace.csv` 末尾 250ms）**：
  - `.71` 三张卡硬件规格完全一致（均为 RX 6800, 120 SIMD, max 2475 MHz, `power1_cap` 227/203/215 W），但 `Agent 3 (dev=2)` 在 `n` 相同的算子上普遍慢 `+16%~+32%`（如 `imma_gr_finish_up_128cta` `9.94/9.95 -> 11.56 us`、`imma_u8_router_shgate` `11.15/11.13 -> 13.93 us`、`gdn_state_seqs_kernel` `7.75/7.84 -> 10.32 us`）。
  - `imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel`（以下为 **block 数**，对应 `n_pad = 2048/3072/3840/4608`）：`A1` (`n=387`: `256`×78, `384`×78, `480`×231)、`A2` (`n=387`: `256`×156, `480`×231)、`A3` (`n=619`: `256`×310, `384`×78, `576`×231)，`A3` 多出 `+2.95 ms / 250ms`。
- **`auto` vs `high` 功耗策略实测（已恢复 `auto`）**：`auto` `verify_ms=9.641 / avg_beat_ms=10.723 / tail_verify_ms=8.340` vs `high` `verify_ms=9.810 (+0.169 ms) / avg_beat_ms=10.887 / tail_verify_ms=8.472`（`high` 抬高常驻 `mclk/socclk/dcefclk` 静态功耗，挤占共享 PPT 功耗墙）。
- **`HERD_ROCM_ROUTER_R4_OPT=1 vs 0`（`.71:/tmp/router_opt_ab_results.json`，`VGPR=69 vs 44`，均 `toks_eq_ref=true`）**：`ropt_1` `verify_ms=9.642 / avg_beat_ms=10.690` vs `ropt_0` `verify_ms=9.647 (+0.005) / avg_beat_ms=10.682 (-0.008)`，中性无净收益。
- **`router_shgate` `R4_CACHE_C=4/6`**：ELF `.note` 显示 `4/6/8` 全为 `VGPR=69`（LLVM 在 `#pragma unroll` 下自动提升 load 跨 `__syncthreads()` 保活），已从 `/tmp/bak_router_cache.hip` 回滚。
- **`HERD_ROCM_TP3_SHARED_BAL=3`（将 `shared` 从 `rank 2` 移至 `rank 1`，`.71:/tmp/sb3_ab_results.json`）**：`sb2_ctrl` `verify_ms=9.629 / avg_beat_ms=10.678 / accept=17/40 / toks_eq_ref=true` vs `sb3_opt` `verify_ms=9.735 (+0.106 ms) / avg_beat_ms=10.787 / accept=16/40 / toks_eq_ref=false` → 变慢且 token 分岔，已按门禁拒绝并从 `/tmp/bak_sym_tp3_sb3.hpp` 回滚。

### 5.26 `HERD_ROCM_U4_PQ256_FS_R4T`（四行权重复用）0-ULP 三臂筛选与 `A3` `prequant` 计数差异溯源

- **`A3` 上 `prequant_256cta_r4_fullsmem_opt_kernel` 多出 `232` 次调用溯源**：
  - 三卡总 `u4_c64` 调用数几乎一致（`A1`: `387+351=738`, `A2`: `387+321=708` 另 `+30` 在 `rN`, `A3`: `619+120=739`）。
  - `A3`（`rank 2`, `gdn 6/12`）多出的 `232` 次 `gx=65536`（`n_pad=2048`，`310 - 78 = 232`；对应 `fw_rN` 减少 `231` 次，`351 -> 120`）因 `n_in=1536` 满足 `HERD_ROCM_DENSE_256CTA_R4_N512=1` 从 `fw_rN`（`avg=9.55 us`）切到了 `prequant_256cta`（`avg=8.43 us`，反而更快）；`gx=147456`（`n_pad=4608`, `576` blocks, `n=231`, `avg=15.30 us`）比 `A1/A2` 的 `gx=122880`（`n_pad=3840`, `480` blocks, `avg=12.90/13.02 us`）多出约 `0.54 ms / 250ms`。
- **`HERD_ROCM_U4_PQ256_FS_R4T` 改动与 ELF `.note`（`features/grouped-moe/src/imma_u4_experts.hip`，默认 `OFF=0` + fail-closed）**：
  - 原核 `prequant_256cta_r4_fullsmem_opt_kernel`：`LDS=8704 B, SGPR=30, VGPR=34, private=0`。
  - `R4T=1`（`128t_r4_fs_r4t_kernel`）：`LDS=8704 B, SGPR=34, VGPR=46, private=32`。
  - `R4T=2`（`256t_r4_fs_r4t_kp8_kernel`）：`LDS=9216 B, SGPR=34, VGPR=46, private=32`。
- **三臂同轮筛选（`.71:/tmp/pq256_r4t_screen_results.json`，叠加 24 开关栈，全部 `rc=0`, `capture-ok=12`, `accept=17/40`, `toks_eq_ref=true`，收尾 `No KFD PIDs currently running`）**：
  - `r0_ctrl`（`0`）：**`verify_ms=9.629` / `avg_beat_ms=10.678`** / `tail_verify_ms=8.757`。
  - `r1_128t`（`1`）：`verify_ms=9.733 (+0.104)` / `avg_beat_ms=10.794` / `tail_verify_ms=8.375`。
  - `r2_kp8`（`2`）：`verify_ms=9.757 (+0.128)` / `avg_beat_ms=10.813` / `tail_verify_ms=8.339`。
- **结论**：RX 6800 拥有 128 MB Infinity Cache，`w_u4` 重读高命中，`4-row/thread` 引发 `private=32 B` 栈溢出且降低每线程访存并行度，两个变体均显著退化（`+0.104 / +0.128 ms`）。保持 `HERD_ROCM_U4_PQ256_FS_R4T` 默认 `OFF=0` + fail-closed，不晋升。

### 5.27 `HERD_ROCM_GR_FINISH_DROP_B2=1`（消除 `imma_gr_finish_up_128cta_rN_kernel<4>` 第 2 个全块 barrier）双轮 8 臂 ABBA 裁决（不晋升）

- **改动（`features/grouped-moe/src/imma_repack.hip`，默认 `OFF=0` + fail-closed，`third_party/upstream` 零修改）**：
  - 在 `imma_gr_finish_up_128cta_rN_kernel` 增加模板参数 `DROP_B2`（仅用于 `P1_PAR4 && R==4 && SPLIT_BUF`）：将 `s_wsum4` 提升到函数顶部 `s_wsum4_top[4][8]`，删除 Phase 1 末尾冗余的 256T `__syncthreads()`（`4 -> 3` barrier），保留 `UPDATE_R` 之后的无条件 `__syncthreads()` 同步，将 `lo_su` 求和移至 epilogue 读取（`k4==0`），严格 0-ULP。
- **ELF `.note` 实测（`gfx1030`）**：
  - 原核（`DROP_B2=0`）：`LDS=2336 B, SGPR=23, VGPR=36, private=0`。
  - 新核（`DROP_B2=1`）：**`LDS=2320 B (-16 B), SGPR=23, VGPR=36 (+0), private=0`**。
- **四臂 ABBA 确认（`.71:/tmp/drop_b2_abba_results.json`，叠加 24 开关栈，全部 `rc=0`, `capture-ok=12`, `accept=17/40`, `toks_eq_ref=true`，收尾 `No KFD PIDs currently running`）**：
  - `ctrl_r1`（`0`）：`verify_ms=9.743` / `avg_beat_ms=10.832` / `tail_verify_ms=8.341`。
  - `opt_r1`（`1`）：**`verify_ms=9.632`** / **`avg_beat_ms=10.687`** / `tail_verify_ms=8.588`。
  - `opt_r2`（`1`）：**`verify_ms=9.656`** / **`avg_beat_ms=10.700`** / `tail_verify_ms=8.342`。
  - `ctrl_r2`（`0`）：`verify_ms=9.672` / `avg_beat_ms=10.731` / `tail_verify_ms=8.331`。
- **结论**：`ctrl` 均值 `verify_ms=9.7075 ms`（`[9.672, 9.743]`）/ `avg_beat_ms=10.7815 ms`（`[10.731, 10.832]`）vs `opt` 均值 **`verify_ms=9.6440 ms`**（`[9.632, 9.656]`）/ **`avg_beat_ms=10.6935 ms`**（`[10.687, 10.700]`）。同轮 ABBA 净变化 **`verify_ms=-0.0635 ms (-0.65%)`**、**`avg_beat_ms=-0.0880 ms (-0.82%)`**（同轮区间零重叠）；**但需审慎并列**：本轮 `ctrl`（`9.7075 ms`）较前两轮 24 开关读数（`9.629 / 9.636 / 9.656 ms`）存在 `+0.05~0.08 ms` 跨轮漂移，`opt` 绝对值 `9.6440 ms` 并未超越历史最好（23 开关 `9.6175 ms`），补跑第二轮 ABBA 确认（`.71:/tmp/drop_b2_abba2_results.json`，全部 `rc=0`, `capture-ok=12`, `accept=17/40`, `toks_eq_ref=true`）：
  - **第二轮 ABBA**：`ctrl_r1=9.622 / 10.681`, `opt_r1=9.698 / 10.761`, `opt_r2=9.660 / 10.733`, `ctrl_r2=9.650 / 10.709` → `ctrl` 均值 **`9.6360 / 10.6950 ms`** vs `opt` 均值 **`9.6790 / 10.7470 ms`**（**`Δ=+0.0430 ms` 反转**）。
  - **8 臂合并**：`ctrl` 均值 `9.6718 ms`（`[9.622, 9.743]`）vs `opt` 均值 `9.6615 ms`（`[9.632, 9.698]`），净差异仅 `-0.0103 ms (-0.11%)` 且大幅交错 → **不晋升**，保持默认 `OFF=0` + fail-closed。

### 5.28 `ROCR_VISIBLE_DEVICES` 物理卡重映射排除与 `v1536`/`r4t` 消除 `z4` scratch spill（`private: 32 -> 0`）

- **`ROCR_VISIBLE_DEVICES` 物理卡重映射四臂筛选（`.71:/tmp/gpu_order_screen_results.json`，叠加 24 开关栈，全部 `rc=0`, `capture_ok=12`, `accept=17/40`, `toks_eq_ref=true`，收尾 `No KFD PIDs currently running`）**：
  - `ord_012`（`0,1,2`）：**`verify_ms=9.657` / `avg_beat_ms=10.704` / `tail_verify_ms=8.299`**。
  - `ord_021`（`0,2,1`）：`verify_ms=9.669 (+0.012)` / `avg_beat_ms=10.742` / `tail_verify_ms=8.355`。
  - `ord_120`（`1,2,0`，227W `GPU[0]` 任 `rank 2`）：`verify_ms=9.668 (+0.011)` / `avg_beat_ms=10.725` / `tail_verify_ms=8.323`。
  - `ord_201`（`2,0,1`）：`verify_ms=9.709 (+0.052)` / `avg_beat_ms=10.782` / `tail_verify_ms=8.298`。
  - **结论**：排除「物理卡 `GPU[2]` 硬件体质/功率墙瓶颈」假设，`0,1,2` 保持默认最优；`Agent 3` 单算子变慢属逻辑 `rank 2` 持续满载/低空隙特征。
- **`const uint4 z4` scratch spill 定位与修复（`features/grouped-moe/src/imma_u4_experts.hip`，默认 `OFF=0` + fail-closed）**：
  - 反汇编定位 `v1536` 与 `r4t` 的 `private=32` 源于 `const uint4 z4 = make_uint4(0x80808080u, ...)` 被 Clang 物化为 4 条 `buffer_store_dword ... s[0:3]` scratch 写入。
  - 改为 `if (r < rows) ... else s4[...] = make_uint4(...)` 后重编 ELF `.note` 证实三核全部归零：
    - `opt_v1536_kernel`：`LDS=8704 B, SGPR=30 (-4), VGPR=34 (+0), private=0 (原 32)`。
    - `128t_r4_fs_r4t_kernel`：`LDS=8704 B, SGPR=28 (-6), VGPR=46, private=0 (原 32)`。
    - `256t_r4_fs_r4t_kp8_kernel`：`LDS=9216 B, SGPR=26 (-8), VGPR=46, private=0 (原 32)`。
  - 已在 `.71` 启动 `private=0` 版四臂同轮公平重测（`/tmp/run_pq_clean_screen.py`）。

### 5.29 `private=0` 钢铁人版 `V1536` 与 `R4T` 四臂同轮公平筛选

- **四臂实测（`.71:/tmp/pq_clean_screen_results.json`，基于干净 24 开关栈，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`）**：
  - `c0_ctrl`（原版 `256T, 2-row/thread, VGPR=34, private=0`）：`verify_ms=9.678` / `avg_beat_ms=10.758` / `tail_verify_ms=8.314`（`toks_eq_ref=true`）。
  - **`c1_v1536`（`256T, n_in=1536 uint4, VGPR=34, private=0`）**：**`verify_ms=9.650 (-0.028)`** / **`avg_beat_ms=10.706 (-0.052)`** / **`tail_verify_ms=8.290 (-0.024)`**（`toks_eq_ref=true`）。
  - `c2_r4t128`（`128T, 4-row/thread, VGPR=46, private=0`）：`verify_ms=9.710 (+0.032)` / `avg_beat_ms=10.762` / `tail_verify_ms=8.363`（`toks_eq_ref=true`）。消除 `z4` spill 后较 `§5.26`（`+0.104 ms`）追回 `0.072 ms`，但仍慢于原版。
  - `c3_r4tkp8`（`256T, 4-row/thread, k_p=8, VGPR=46, private=0`）：`verify_ms=9.695 (+0.017)` / `avg_beat_ms=10.743` / `tail_verify_ms=8.362`。消除 `z4` spill 后较 `§5.26`（`+0.128 ms`）追回 `0.111 ms`，但仍略慢于原版。
- **结论**：`HERD_ROCM_U4_PQ256_FS_R4T` 保持默认 `OFF=0` + fail-closed，不晋升（已完成 Steelman `private=0` 验证）。`HERD_ROCM_U4_PQ256_V1536=1` 为唯一三项全优胜出，已在 `.71` 上基于干净 24 开关栈（不含 `DROP_B2`）启动四臂 ABBA 确认（`/tmp/run_v1536_abba.py`）。

### 5.30 `HERD_ROCM_U4_PQ256_V1536=1` 四臂 ABBA 裁决（不晋升）

- **四臂 ABBA 实测（`.71:/tmp/v1536_abba_results.json`，基于干净 24 开关栈、不含 `DROP_B2`，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`，收尾 `No KFD PIDs currently running`）**：
  - `ctrl_r1`（`0`）：`verify_ms=9.695` / `avg_beat_ms=10.764` / `tail_verify_ms=8.345`（`draft_ms=0.775`, `commit_ms=0.294`）。
  - `opt_r1`（`1`）：`verify_ms=9.672` / `avg_beat_ms=10.728` / `tail_verify_ms=8.362`（`draft_ms=0.755`, `commit_ms=0.300`）。
  - `opt_r2`（`1`）：`verify_ms=9.663` / `avg_beat_ms=10.717` / `tail_verify_ms=8.336`（`draft_ms=0.758`, `commit_ms=0.297`）。
  - `ctrl_r2`（`0`）：**`verify_ms=9.617` / `avg_beat_ms=10.646`** / `tail_verify_ms=8.637`（`draft_ms=0.738`, `commit_ms=0.290`）。
- **汇总与裁决**：`ctrl` 均值 **`verify_ms=9.6560 ms`**（`[9.617, 9.695]`）/ **`avg_beat_ms=10.7050 ms`**（`[10.646, 10.764]`）vs `opt` 均值 `verify_ms=9.6675 ms`（`[9.663, 9.672]`）/ `avg_beat_ms=10.7225 ms`（`[10.717, 10.728]`）。净变化 `verify_ms=+0.0115 ms (+0.12%)`、`avg_beat_ms=+0.0175 ms (+0.16%)`，区间完全交错 → **不晋升**，保持 `HERD_ROCM_U4_PQ256_V1536` 默认 `OFF=0` + fail-closed。
- **现行规范栈锚点**：现行 **24 开关栈**（§5.24 纳入 `MOE_DOWN_R4_LV64=1`）8 臂合并均值 **`verify_ms=9.6360 ms`**（`77.71%` of `7.488 ms`，距 `<= 9.360 ms` 目标差 **`-0.2760 ms`**，`avg_beat=10.6933 ms`）；23 开关最低单轮 ABBA 均值为 `9.6175 ms`（二者差异在跨轮漂移内）。

### 5.31 `GR R=2` 已有默认 `OFF` 开关四臂同轮快筛（不晋升）

- **四臂同轮快筛实测（`.71:/tmp/gr_r2_screen_results.json`，基于干净 24 开关栈、零源码改动，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`，收尾 `No KFD PIDs currently running`）**：
  - `arm0_ctrl`（无额外开关）：**`verify_ms=9.630`** / `avg_beat_ms=10.686` / `tail_verify_ms=8.306`（`draft_ms=0.753`, `commit_ms=0.303`）。
  - `arm1_down_r2`（`HERD_ROCM_GR_DOWN_R2_FULLSMEM=1`）：`verify_ms=9.641 (+0.011)` / `avg_beat_ms=10.679 (-0.007)` / `tail_verify_ms=8.323`（`draft_ms=0.747`, `commit_ms=0.291`）。
  - `arm2_par2`（`HERD_ROCM_GR_FINISH_P1_PAR2=1`）：`verify_ms=9.652 (+0.022)` / `avg_beat_ms=10.696 (+0.010)` / `tail_verify_ms=8.288`（`draft_ms=0.764`, `commit_ms=0.279`）。
  - `arm3_both`（两者同开）：`verify_ms=9.640 (+0.010)` / `avg_beat_ms=10.684 (-0.002)` / `tail_verify_ms=8.342`（`draft_ms=0.758`, `commit_ms=0.286`）。
- **结论**：两个开关在同轮快筛下 `verify_ms` 均略高于 `ctrl`（`+0.010 ~ +0.022 ms`，属噪声级/中性），无晋升信号，无需补跑 ABBA；均保持默认 `OFF=0` + fail-closed。

### 5.32 P1（`HERD_ROCM_GR_FINISH_P1_PF_SPLIT`）与 P2（`HERD_ROCM_GR_DOWN_U2`）实现、ELF 与四臂快筛

- **24 开关栈 `rocprofv3` 剖面锚点（`.71:/tmp/prof_r4_24sw/r4_kernel_trace.csv`，末尾 250ms）**：非 AR Top-1 为 `imma_gr_finish_up_128cta_rN_kernel<4,false,false,true,false,false,true,false>`（`18.79 ms`, `A1=5.71/A2=5.71/A3=7.37`, `n=567`），Top-4 为 `imma_gr_down_prequant_rN_kernel<4,false,true,true>`（`13.57 ms`, `A1=4.29/A2=4.29/A3=4.99`, `n=567`）。
- **ELF `.note` 实测（`gfx1030`，全部 `priv=0`，默认 `OFF=0` + fail-closed）**：
  - `HERD_ROCM_GR_FINISH_P1_PF_SPLIT`：`0` 原核 `LDS=2336, SGPR=23, VGPR=36`；`1`（`P1_PF_UP+SPLIT_BUF`）`LDS=2336, SGPR=32, VGPR=40`；`2`（再加尾声 8 个 `gr_xn` 提前预取）`LDS=2336, SGPR=32, VGPR=42`。
  - `HERD_ROCM_GR_DOWN_U2`：`0` 原核 `LDS=9472, SGPR=20, VGPR=37`；`1`（`#pragma unroll 2`）`LDS=9472, SGPR=20, VGPR=47`。
- **四臂同轮快筛（`.71:/tmp/grp1p2_screen_results.json`，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`，收尾 `No KFD PIDs currently running`）**：
  - `arm0_ctrl`：`verify_ms=9.649` / `avg_beat_ms=10.819`（注：`commit_ms=0.387` 离群，其余三臂 `0.290-0.312`，主对比以 `verify_ms` 为准）/ `draft_ms=0.783` / `tail_verify_ms=8.344`。
  - `arm1_p1_m1`（`P1_PF_SPLIT=1`）：`verify_ms=9.618 (-0.031)` / `avg_beat_ms=10.689` / `draft_ms=0.759` / `commit_ms=0.312` / `tail_verify_ms=8.347`。
  - `arm2_p1_m2`（`P1_PF_SPLIT=2`）：**`verify_ms=9.601 (-0.048)`** / `avg_beat_ms=10.639` / `draft_ms=0.748` / `commit_ms=0.290` / `tail_verify_ms=8.402`（刷新历史单轮最低）。
  - `arm3_p2_u2`（`GR_DOWN_U2=1`）：`verify_ms=9.679 (+0.030)` / `avg_beat_ms=10.748` / `draft_ms=0.764` / `commit_ms=0.305` / `tail_verify_ms=8.388`（保持默认 `OFF=0` 不晋升）。

### 5.33 `HERD_ROCM_GR_FINISH_P1_PF_SPLIT=2` 四臂 ABBA 裁决（晋升为第 25 开关）

- **四臂 ABBA 实测（`.71:/tmp/p1m2_abba_results.json`，基于干净 24 开关栈、不含 `DROP_B2`/`V1536`/`R4T`/`GR_DOWN_U2`，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`，收尾 `No KFD PIDs currently running`）**：
  - `ctrl_r1`（`0`）：`verify_ms=9.639` / `avg_beat_ms=10.711` / `draft_ms=0.772` / `commit_ms=0.301` / `tail_verify_ms=8.289`。
  - `opt_r1`（`2`）：**`verify_ms=9.602`** / **`avg_beat_ms=10.666`** / `draft_ms=0.770` / `commit_ms=0.294` / `tail_verify_ms=8.584`。
  - `opt_r2`（`2`）：**`verify_ms=9.614`** / **`avg_beat_ms=10.692`** / `draft_ms=0.780` / `commit_ms=0.297` / `tail_verify_ms=8.613`。
  - `ctrl_r2`（`0`）：`verify_ms=9.679` / `avg_beat_ms=10.747` / `draft_ms=0.752` / `commit_ms=0.316` / `tail_verify_ms=8.631`。
- **均值、极差与差值（`opt - ctrl`）**：
  - `verify_ms`：`ctrl` 均值 `9.6590 ms`（`[9.639, 9.679]`）vs `opt` 均值 **`9.6080 ms`**（`[9.602, 9.614]`），净变化 **`-0.0510 ms (-0.53%)`**，区间**完全无重叠**（间隔 `0.025 ms`）；两对轮内配对同向下降（`opt_r1-ctrl_r1=-0.037 ms`，`opt_r2-ctrl_r2=-0.065 ms`）。
  - `avg_beat_ms`：`ctrl` 均值 `10.7290 ms`（`[10.711, 10.747]`）vs `opt` 均值 **`10.6790 ms`**（`[10.666, 10.692]`），净变化 **`-0.0500 ms (-0.47%)`**，区间**完全无重叠**（间隔 `0.019 ms`）。
  - 其余分项：`draft_ms` 均值 `+0.0130 ms`（`0.7620 -> 0.7750`，有重叠）；`commit_ms` 均值 `-0.0130 ms`（`0.3085 -> 0.2955`，无异常毛刺）；`tail_verify_ms` 均值 `+0.1385 ms`（`8.4600 -> 8.5985`，`ctrl_r1=8.289` 偏低导致区间包裹）。
- **跨轮锚点对比与晋升结论**：本轮 `ctrl_r2` 漂移至 `9.679 ms`，但两臂 `opt`（`9.602 / 9.614`）及均值（`9.6080 ms`）均低于 `ctrl_r1`（`9.639 ms`）与 24 开关规范锚点（`9.6360 ms`，净降 **`-0.0280 ms`**）；叠加 `§5.32` 独立筛选 `arm2_p1_m2=9.601 ms`，已跨两轮稳定落在 `9.601-9.614 ms`。物理上限占比由 **`77.71%`** 提升至 **`77.94%`**（距 `<= 9.360 ms` 目标差 **`-0.2480 ms`**）。
- **裁决**：晋升 **`HERD_ROCM_GR_FINISH_P1_PF_SPLIT=2`** 为现行 **第 25 开关**（源码保持默认 `OFF=0` + fail-closed）。

### 5.34 HERD_ROCM_GR_FINISH_P2_PF_META=1 晋升第 26 开关与 GU_R4_FS_PF_GU=1 淘汰

- ELF .note 实测（gfx1030，全部 priv=0，默认 OFF=0 + fail-closed）：
  - HERD_ROCM_GR_FINISH_P2_PF_META=1（imma_gr_finish_up_128cta_rN_kernel<4,...,P1_PF_SPLIT=2,P2_PF_META=1>）：SGPR=32, VGPR=48（原 VGPR=42，+6，远低于 64 cliff）。
  - HERD_ROCM_MOE_GU_R4_FS_PF_GU=1（gu_sk2_dedup_r4_fs_lv64_kernel<...,false,PAIR_LOAD=1>）：SGPR=51/32, VGPR=51（原 VGPR=59）。
- 四臂正交快筛（.71:/tmp/p2meta_pfgu_screen_results.json，基于 25 开关栈，全部 rc=0, capture_ok=12, accept=17/40 (42.5%), toks_eq_ref=true，收尾 No KFD PIDs currently running）：
  - arm0_ctrl（25 开关基线）：verify_ms=9.589 / avg_beat_ms=10.644 / draft_ms=0.758 / commit_ms=0.297 / tail_verify_ms=8.327。
  - arm1_p2meta（+P2_PF_META=1）：verify_ms=9.536 (-0.053) / avg_beat_ms=10.634 / draft_ms=0.756 / commit_ms=0.341 / tail_verify_ms=8.354。
  - arm2_pfgu（+GU_R4_FS_PF_GU=1）：verify_ms=9.634 (+0.045) / avg_beat_ms=10.679 / draft_ms=0.751 / commit_ms=0.294 / tail_verify_ms=8.387（退化，保持默认 OFF=0）。
  - arm3_both（+P2_PF_META=1 +GU_R4_FS_PF_GU=1）：verify_ms=9.585 (-0.004) / avg_beat_ms=10.623 / draft_ms=0.756 / commit_ms=0.282 / tail_verify_ms=8.351（两效应完全可加：GU_R4_FS_PF_GU 叠加态仍退化 +0.049 ms）。
- HERD_ROCM_GR_FINISH_P2_PF_META=1 四臂 ABBA 裁决（.71:/tmp/p2meta_abba_results.json，基于干净 25 开关栈，全部 rc=0, capture_ok=12, accept=17/40 (42.5%), toks_eq_ref=true，收尾 No KFD PIDs currently running）：
  - ctrl_r1（0）：verify_ms=9.583 / avg_beat_ms=10.623 / draft_ms=0.753 / commit_ms=0.287 / tail_verify_ms=8.649。
  - opt_r1（1）：verify_ms=9.522 / avg_beat_ms=10.567 / draft_ms=0.759 / commit_ms=0.285 / tail_verify_ms=8.386。
  - opt_r2（1）：verify_ms=9.548 / avg_beat_ms=10.616 / draft_ms=0.761 / commit_ms=0.306 / tail_verify_ms=8.332。
  - ctrl_r2（0）：verify_ms=9.590 / avg_beat_ms=10.642 / draft_ms=0.757 / commit_ms=0.294 / tail_verify_ms=8.329。
- 汇总（opt - ctrl）与晋升结论：
  - verify_ms：ctrl 均值 9.5865 ms（[9.583, 9.590]，漂移仅 0.007 ms）vs opt 均值 9.5350 ms（[9.522, 9.548]），净降 -0.0515 ms (-0.54%)，区间完全无重叠（间隔 0.035 ms）；轮内配对同向大降（-0.061 ms / -0.042 ms）。
  - avg_beat_ms：ctrl 均值 10.6325 ms（[10.623, 10.642]）vs opt 均值 10.5915 ms（[10.567, 10.616]），净降 -0.0410 ms (-0.39%)，区间完全无重叠。
  - 物理上限占比由 77.94% 提升至 78.53%（距 <= 9.360 ms 目标差 -0.1750 ms）。
- 裁决：晋升 HERD_ROCM_GR_FINISH_P2_PF_META=1 为现行第 26 开关；HERD_ROCM_MOE_GU_R4_FS_PF_GU 保持默认 OFF=0。

### 5.35 权重冷元数据 vs 激活热元数据 PF_META 五臂快筛（pfmeta3）

- ELF .note 实测（gfx1030，全部 priv=0，默认 OFF=0 + fail-closed）：
  - HERD_ROCM_GR_DOWN_PF_META=1（imma_gr_down_prequant_rN_kernel<4,false,true,true,false,true>）：SGPR=26, VGPR=45（原 VGPR=37）。
  - HERD_ROCM_MOE_DOWN_R4_PF_META=1（down_fw256_dedup_r4_lv64_kernel<...,true,true>）：SGPR=46/30, VGPR=57/55（原 VGPR=55/52）。
  - HERD_ROCM_U4_PQ256_PF_META=1（imma_u4_c64_prequant_256cta_r4_fullsmem_opt_pfmeta_kernel）：SGPR=30, VGPR=43（原 VGPR=34）。
  - HERD_ROCM_MOE_GU_R4_PF_META=1（gu_sk2_dedup_r4_fs_lv64_kernel<...,false,false,true>）：SGPR=54/30, VGPR=64（原 VGPR=59，精准卡在 4 CTA/CU ceiling，待 §5.36 快筛）。
- 五臂快筛（.71:/tmp/pfmeta3_screen_results.json，基于 26 开关栈，全部 rc=0, accept=17/40 (42.5%)）：
  - arm0_ctrl（26 开关基线）：verify_ms=9.573 / avg_beat_ms=10.619 / draft_ms=0.758 / commit_ms=0.288 / toks_eq_ref=true。
  - arm1_grdn（+GR_DOWN_PF_META=1）：verify_ms=9.595 (+0.022) / avg_beat_ms=10.625 / draft_ms=0.750 / commit_ms=0.280（seg_su/seg_sc 为上核刚写热元数据，保持 OFF=0）。
  - arm2_dn（+DOWN_R4_PF_META=1）：verify_ms=9.538 (-0.035) / avg_beat_ms=10.588 / draft_ms=0.750 / commit_ms=0.300 / toks_eq_ref=true（wd_sum/wd_sc 为权重冷元数据，进入 §5.36 与 GU_R4_PF_META 联合评估）。
  - arm3_pq（+PQ256_PF_META=1）：verify_ms=9.616 (+0.043) / avg_beat_ms=10.663 / draft_ms=0.756 / commit_ms=0.291（含热的 x_sums/x_scales 且 VGPR 34->43，保持 OFF=0）。
  - arm4_all3（全开）：verify_ms=9.596 (+0.023) / avg_beat_ms=10.649 / draft_ms=0.749 / commit_ms=0.304（印证 GR_DOWN 与 PQ256 应保持关闭）。

### 5.36 `HERD_ROCM_MOE_GU_R4_SERIAL` 行重分实验（不晋升）

- **前提纠正（代码裁决）**：GU 的 `half=tid>>7` 并非 gate/up 分工，而是**同一输出行的 split-K 两个半区**（权重/激活 K 分片）；`half==1` 写入 `sp_g_sep/sp_u_sep`，barrier 后由 `half==0` 的 `emit_row` 做 `ag+sp_g`、`au+sp_u` 求和。原“各半独立 emit”必丢一半 K，非 0-ULP，弃用。
- **实际等价方案（行重分）**：每 half 128 线程负责 **16 个不重叠输出行 × 全 K**，每行 8 lane；每输出元素的 `__dp4a` 乘积集合不变、uint32 模加结合/交换、浮点 epilogue 逐字不变，故严格 0-ULP；新核删除 `sp_g_sep/sp_u_sep` 与尾部 barrier。远端 `features/grouped-moe/src/imma_u4_experts.hip` 以旧 GU 核同族模板克隆为 `..._lv64_ser_kernel`，仅在既有 LV64 派发命中条件内分流；备份 `.71:/tmp/bak_gu_serial_20261222`，修改后 MD5 `d1f30b86c6f7e4d1ea4aa2f3f35a2b20`。
- **ELF 正确配对（`gfx1030`，YAML 按键排序须注意 `.group_segment_fixed_size` 位于 `.name` 之前）**：现行栈实例新核 `<true,false,false,false>` 为 `VGPR=58/SGPR=55/LDS=8320B/priv=0`；旧核同模板为 `VGPR=59/SGPR=51/LDS=9344B/priv=0`（LDS 差值恰为删除的两个 `128×4B` 数组 `1024B`）。`PF_META` 实例参考：新核 `VGPR=61/SGPR=58/LDS=8320B/priv=0`，旧核 `VGPR=64/SGPR=54/LDS=9344B/priv=0`。构建仅 `strata-poly` 目标，`BUILD_RC=0`。
- **四臂 ABBA（`.71:/tmp/run_gu_serial_abba.py` → `/tmp/gu_serial_abba_results.json`，26 开关栈，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`，收尾 `No KFD PIDs currently running`）**：
  - `ctrl_r1`（`0`）：`verify_ms=9.557` / `avg_beat_ms=10.600` / `tail_verify_ms=8.369`。
  - `opt_r1`（`1`）：`verify_ms=9.567` / `avg_beat_ms=10.628` / `tail_verify_ms=8.363`。
  - `opt_r2`（`1`）：`verify_ms=9.563` / `avg_beat_ms=10.607` / `tail_verify_ms=8.392`。
  - `ctrl_r2`（`0`）：`verify_ms=9.579` / `avg_beat_ms=10.647` / `tail_verify_ms=8.355`。
  - 汇总（`opt - ctrl`）：`verify_ms` ctrl 均值 `9.5680 ms [9.557, 9.579]` vs opt 均值 `9.5650 ms [9.563, 9.567]`，净差 `-0.0030 ms (-0.03%)`，opt 窄区间完全落入 ctrl；`avg_beat_ms` ctrl `10.6235` vs opt `10.6175`（`-0.0060 ms -0.06%`）。
- **裁决**：正确性与 0-token 差异通过但收益完全处于噪声内，**不晋升**；`HERD_ROCM_MOE_GU_R4_SERIAL` 保持默认 `OFF=0` + fail-closed；后续勿再以“删除跨 half 交换/barrier 必然提速”为由重复投入。

### 5.37 `MOE_GU_R4_PF_META` + `MOE_DOWN_R4_PF_META` 联合与单因子 ABBA（边际，不晋升）

- **口径与 ELF**：脚本 `.71:/tmp/run_gudnpf_abba.py`，结果为 `/tmp/gudnpf_abba_results.json`、`/tmp/gudnpf_abba_dn_results.json`、`/tmp/gudnpf_abba_gu_results.json`；均基于 26 开关栈，12 臂逐一核验为 `rc=0`、`capture_ok=12`、`accept=17/40 (42.5%)`、`toks_eq_ref=true`。`GU PF_META` 旧核 `<true,false,false,true>` / `<false,false,false,true>` 均为 `VGPR=64`，`SGPR` 分别为 `54/30`，`LDS=9344B`，`private/spill=0`；`DOWN PF_META` `<true,true,true>` / `<false,true,true>` 为 `VGPR=57/55`，`SGPR=46/30`，`LDS=2240B`，`private/spill=0`。
- **12 臂原始读数（ms）**：

  | 组 | 臂（GU/DOWN PF_META） | verify | avg_beat | draft | commit | tail_verify |
  |---|---:|---:|---:|---:|---:|---:|
  | both | ctrl_r1（0/0） | 9.574 | 10.640 | 0.756 | 0.311 | 8.353 |
  | both | opt_r1（1/1） | 9.569 | 10.660 | 0.773 | 0.318 | 8.356 |
  | both | opt_r2（1/1） | 9.565 | 10.622 | 0.748 | 0.309 | 8.327 |
  | both | ctrl_r2（0/0） | 9.584 | 10.669 | 0.769 | 0.316 | 8.381 |
  | down-only | ctrl_r1（0/0） | 9.563 | 10.623 | 0.760 | 0.300 | 8.369 |
  | down-only | opt_r1（0/1） | 9.601 | 10.665 | 0.762 | 0.301 | 8.322 |
  | down-only | opt_r2（0/1） | 9.574 | 10.632 | 0.748 | 0.310 | 8.311 |
  | down-only | ctrl_r2（0/0） | 9.574 | 10.622 | 0.750 | 0.298 | 8.356 |
  | gu-only | ctrl_r1（0/0） | 9.570 | 10.759 | 0.800 | 0.390 | 8.354 |
  | gu-only | opt_r1（1/0） | 9.569 | 10.623 | 0.763 | 0.291 | 8.373 |
  | gu-only | opt_r2（1/0） | 9.555 | 10.607 | 0.756 | 0.297 | 8.598 |
  | gu-only | ctrl_r2（0/0） | 9.587 | 10.631 | 0.751 | 0.293 | 8.398 |

- **汇总（`opt - ctrl`）**：
  - `both`：`verify_ms` ctrl `9.5790 [9.574, 9.584]` vs opt `9.5670 [9.565, 9.569]`，净差 `-0.0120 ms (-0.13%)`；形式上区间分离但间隔仅 `0.005 ms`。`avg_beat_ms` ctrl `10.6545 [10.640, 10.669]` vs opt `10.6410 [10.622, 10.660]`（`-0.0135 ms`），区间重叠，故两个主指标未同时过门。
  - `down-only`：`verify_ms` ctrl `9.5685 [9.563, 9.574]` vs opt `9.5875 [9.574, 9.601]`，净差 `+0.0190 ms (+0.20%)`；`avg_beat_ms` 亦由 `10.6225` 退化至 `10.6485`（`+0.0260 ms`）。单因子明确为负，`HERD_ROCM_MOE_DOWN_R4_PF_META` 保持 `OFF=0`。
  - `gu-only`：`verify_ms` ctrl `9.5785 [9.570, 9.587]` vs opt `9.5620 [9.555, 9.569]`，净差 `-0.0165 ms (-0.17%)`，但区间间隔仅 `0.001 ms`（边界为 `9.569 vs 9.570`）。`avg_beat_ms` 表面由 `10.6950` 降至 `10.6150`（`-0.0800 ms`），主要来自 `ctrl_r1` 的 `avg_beat=10.759` 及同步偏高的 `draft=0.800/commit=0.390`；相对另一对照臂 `ctrl_r2=10.631`，opt 均值优势仅 `0.0160 ms`，不能把 `-0.0800 ms` 当作稳定单因子收益。
  - **三组不自洽**：单因子简单求和为 `GU -0.0165 + DOWN +0.0190 = +0.0025 ms`，不等于联合 `both -0.0120 ms`，差 `0.0145 ms`；三组效应均落在既往约 `±0.02 ms` 噪声带内。此前同轮快筛 both 的 `-0.102 ms` 到本轮只剩 `-0.0120 ms`，缩水约 `8.5×`（约 8 倍），属未复现的边际信号而非实锤。
- **裁决**：`HERD_ROCM_MOE_GU_R4_PF_META` 与 `HERD_ROCM_MOE_DOWN_R4_PF_META` 本轮**全部保持默认 `OFF=0`**。down 已明确证负；GU 仅列边际候选，必须再做第二轮独立 ABBA 才能议晋升。不得把本节 `-0.012/-0.0165 ms` 写成稳定收益，亦不得更新现行规范基线（仍为 26 开关 `verify_ms=9.5350 ms`，距 `<= 9.360 ms` 尚差 `0.1750 ms`）。

### 5.38 `HERD_ROCM_GR_DOWN_EPI64` epilogue 16→64 线程并行化实验（边际，不晋升）

- **语义边界与严格 0-ULP**：目标为远端 `imma_repack.hip` 的 `imma_gr_down_prequant_rN_kernel`。该核无 `inj_row_base` 参数，也无 `tid == 16` 的并列 `out_inj` 尾段；相关注入尾段位于其后的独立 64-CTA 核，故 EPI64 的 `tid < 64` 映射不会吞掉 inj 写入。旧尾段由 lane `c=0..15` 串行处理 `ri=0..3`，新尾段改为 `tid=ri*16+c`，每线程单算一个 `(ri,c)`；同一输出仍使用完全相同的四项 uint32 模加、`seg_su/seg_sc` metadata 地址、整数 `sd` 公式、唯一浮点乘法与 `partials` 索引，仅线程归属改变，故严格 0-ULP。远端备份为 `.71:/tmp/bak_gr_down_epi64_20261222`，修改后文件 MD5 `60782c9f3d8d1fd1a6b704028e286b87`。
- **ELF 正确配对（`gfx1030`，YAML 按键排序须注意 `.group_segment_fixed_size` 位于 `.name` 之前）**：默认实例与 EPI64 实例均为 `VGPR=37/SGPR=20/LDS=9472B/private=0/VGPR·SGPR spill=0`；新尾段未增加寄存器、LDS 或私有内存。
- **四臂 ABBA（`.71:/tmp/grdown_epi64_abba_results.json`，26 开关栈，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`）**：

  | 臂（EPI64） | verify | avg_beat | draft | commit | tail_verify |
  |---|---:|---:|---:|---:|---:|---:|
  | ctrl_r1（0） | 9.531 | 10.580 | 0.751 | 0.298 | 8.414 |
  | opt_r1（1） | 9.521 | 10.573 | 0.754 | 0.297 | 8.646 |
  | opt_r2（1） | 9.529 | 10.601 | 0.768 | 0.304 | 8.307 |
  | ctrl_r2（0） | 9.539 | 10.606 | 0.765 | 0.302 | 8.331 |

- **汇总（`opt - ctrl`）**：`verify_ms` ctrl 均值 `9.5350 [9.531, 9.539]` vs opt `9.5250 [9.521, 9.529]`，净差 `-0.0100 ms (-0.105%)`，区间形式分离但间隔仅 `0.0020 ms`；`avg_beat_ms` ctrl `10.5930 [10.580, 10.606]` vs opt `10.5870 [10.573, 10.601]`，净差 `-0.0060 ms` 且区间重叠。
- **裁决**：正确性通过但收益仍属噪声边缘，`HERD_ROCM_GR_DOWN_EPI64` 保持默认 `OFF=0`，**不晋升**；现行正式栈仍为 26 开关 `verify_ms=9.5350 ms`（达成率 `78.53%`），不据本轮 opt 均值 `9.5250 ms` 更新规范基线。

### 5.39 KL 根因侦察纠正（`115↔50` 与 sb2 确定性种子）

- **`115↔50` 是 expert id 名次互换，不是槽位或过滤 bug**：`115` 与 `50` 都是全局 routed expert id；样本是 `rows=512` 探针的末行，二者在全局 top-8 数组的 `k=3` 与 `k=4` 名次互换。归属在 mode0/sb2 下不变（`115%3=1` 属 rank0，`50%3=2` 属 rank1）；`sym_tp3_filter_experts_mod3` 只对非本 rank 的原位置写 `-1`/权重 0，不移动、不重排、不交换任何槽。权重证据：ctrl 中 `w115=0.119943 > w50=0.119470`（115 领先 `0.000473`），sb2 中 `w50=0.120456 > w115=0.120116`（50 反超 `0.000340`），即极小 router logits 扰动即可跨过相邻名次阈值。故互换是上游 router 输入/分数已经分叉的表象，不得再写成 mod3 过滤或槽位写错。
- **层号口径纠正**：上述互换的铁证属于 **L1 样本**；旧账本中的“L0 分叉”来自另一套 layer hash/早期标签，不能与本次 top-8 互换证据混写。现有 per-rank 计数探针的 `layer=idx%40` 只是计数取模，并非真实 layer 参数；后续探针必须显式传真实 block index。
- **sb2 的确定性数值种子在 pre-AR 分组与单 rank FP16 舍入**：记 `H(x)` 为 clamp 后 round-to-nearest FP16，`S_low/S_high` 为 shared 专家在接口维 `0:256/256:512` 的两段 partial，`R_rem0/1/2` 为 routed 分组 partial。mode0 的跨 rank 合成为 `((H(S_low+R_rem1) + H(S_high+R_rem2)) + H(R_rem0))`；sb2 为 `((H(S_low+R_rem1) + H(R_rem2)) + H(S_high+R_rem0))`。跨 rank 顺序本身均统一为 `((v0+v1)+v2)`，变的是 `S_high` 在 FP16 舍入前归入哪个局部和。即便 shared/routed 原始 FP32 向量逐 bit 相同，FP32 加法非结合且每 rank 只舍入一次，最终结果也通常不相等；该差随 40 层确定性放大。特别地，rank0 两模式的几何、shared 半块、routed rem 与 k 遍历顺序均不变：若该层上游 `xn`、`sg`、ids/wts 与原始 partial 逐 bit 相同，rank0 的 FP32 局部和与 FP16 pack 必须逐 bit 与 ctrl 相同；实测 rank0 变化只能来自上游输入或装载/量化表示差异。
- **FP32 causal 的证据边界**：现有 FP32 causal 仅覆盖两类 prefill bulk GR-norm 核，尚未接入 decode per-row AR 与 P2P bulk AR；它只能证明 bulk 局部和不经 FP16 截断时轨迹改变，不能覆盖全部 KL 来源。相对 mode0 FP16 ref 时，FP32 化本身就会改变数值轨迹，故 KL 数值不得脱离 ref 身份解释。正式验收前必须预先声明 ref 是 mode0 FP16、同配置 FP32 高精度，还是其他独立参考；不同 ref 的 KL 结论不可混表。历史祖先量级 `kl_sh_mean≈0.031`、`kl_sh_max≈0.158` 本身仍不过 `mean <= 0.01` / `max <= 0.1` 门。
- **修复顺序**：先做 L0/L1 因果探针，逐层比对三 rank 的 `xn` hash、router logits、ids/wts 与 shared/routed partial，并给探针传入真实 layer 参数；若 MoE 前已分叉，优先查 attention/GDN AR 或装载/量化差异，若 MoE 前逐 bit 相同而 MoE 后才分叉，再锁定 shared 分组/FP16 pack。探针定层后才二选一推进：`HERD_ROCM_TP3_AR_FP32_ALL=1`（把 FP32 causal 扩展到全部 AR 表面，消除每 rank FP16 截断但分组仍不同于 ctrl）或 `HERD_ROCM_TP3_SHARED_CANON_PARTIALS=1`（保留 sb2 计算落点，按 ctrl 逻辑分组重构后再舍入）。在此之前不得把改 filter、单纯 FP32 化或单轮 token 相等写成 KL 根因已修。

### 5.40 `GU_R4_PF_META` + `GR_DOWN_EPI64` 叠加两轮 ABBA（成对晋升为第 27/28 开关）

- **口径与 ELF**：脚本 `.71:/tmp/run_stack_gupf_epi64_abba.py`，结果为 `/tmp/stack_gupf_epi64_abba_results.json` 与 `/tmp/stack_gupf_epi64_abba_rep_results.json`；均基于 26 开关栈，只切换 `HERD_ROCM_MOE_GU_R4_PF_META` 与 `HERD_ROCM_GR_DOWN_EPI64`，8 臂逐一复核为 `rc=0`、`capture_ok=12`、`accept=17/40 (42.5%)`、`toks_eq_ref=true`，收尾 `No KFD PIDs currently running`。`GU PF_META` shared/非 shared 实例为 `VGPR=64`、`SGPR=54/30`、`LDS=9344B`、`private/spill=0`；GR down 默认与 EPI64 实例均为 `VGPR=37/SGPR=20/LDS=9472B/private=0/VGPR·SGPR spill=0`。
- **两轮 8 臂原始读数（ms）**：

  | 轮次 / 臂（GU PF_META + GR_DOWN_EPI64） | verify | avg_beat | draft | commit | tail_verify |
  |---|---:|---:|---:|---:|---:|---:|
  | 第1轮 ctrl_r1（0/0） | 9.528 | 10.586 | 0.762 | 0.296 | 8.663 |
  | 第1轮 opt_r1（1/1） | 9.509 | 10.570 | 0.759 | 0.302 | 8.362 |
  | 第1轮 opt_r2（1/1） | 9.505 | 10.579 | 0.767 | 0.307 | 8.366 |
  | 第1轮 ctrl_r2（0/0） | 9.576 | 10.621 | 0.754 | 0.292 | 8.355 |
  | 第2轮 ctrl_r1（0/0） | 9.574 | 10.655 | 0.784 | 0.297 | 8.363 |
  | 第2轮 opt_r1（1/1） | 9.511 | 10.588 | 0.774 | 0.303 | 8.356 |
  | 第2轮 opt_r2（1/1） | 9.516 | 10.563 | 0.756 | 0.291 | 8.382 |
  | 第2轮 ctrl_r2（0/0） | 9.548 | 10.608 | 0.761 | 0.299 | 8.338 |

- **逐轮汇总（`opt - ctrl`）**：
  - 第1轮：`verify_ms` ctrl `9.5520 [9.528, 9.576]` vs opt `9.5070 [9.505, 9.509]`，净差 `-0.0450 ms (-0.47%)`，间隔 `0.0190 ms`；`avg_beat_ms` ctrl `10.6035 [10.586, 10.621]` vs opt `10.5745 [10.570, 10.579]`，净差 `-0.0290 ms (-0.27%)`，间隔 `0.0070 ms`。两项均不重叠，过强门。
  - 第2轮：`verify_ms` ctrl `9.5610 [9.548, 9.574]` vs opt `9.5135 [9.511, 9.516]`，净差 `-0.0475 ms (-0.50%)`，间隔 `0.0320 ms`；`avg_beat_ms` ctrl `10.6315 [10.608, 10.655]` vs opt `10.5755 [10.563, 10.588]`，净差 `-0.0560 ms (-0.53%)`，间隔 `0.0200 ms`。两项均不重叠，再次过强门。
  - 两轮合并 `verify_ms` ctrl `9.5565 [9.528, 9.576]` vs opt `9.51025 [9.505, 9.516]`，合并相对差 `-0.04625 ms (-0.48%)`，合并 verify 区间间隔 `0.0120 ms`。这是同轮相对差的合并口径；`9.51025 ms` 是两轮 opt 的绝对均值，**不得直接写成跨轮规范新锚点**。
- **超加和警戒**：先前单因子 GU 为 `-0.0165 ms`、EPI64 为 `-0.0100 ms`，简单相加仅 `-0.0265 ms`，叠加实测 `-0.04625 ms` 多出约 `-0.0198 ms`（相对快筛 `-0.102 ms` 仍小得多）。由于两轮支持的是叠加栈整体，不是两个效应的可分解因果贡献，多出部分可能是交互收益，也可能包含轮次噪声；报告与后续脚本只能按“成对配置”记账，不得把 `-0.04625 ms` 分别记到两个单开关头上。
- **历史配置**：两个开关当时成对纳入 28 开关栈。`9.5350 − 0.04625 = 9.48875 ms` 是旧路径映射估算，非实测。因 §5.54 发现漏归约，`78.91%` 与 `0.12875 ms` 缺口均撤回；上述 4 个 opt 臂的绝对均值也不能替代正确基线。

### 5.41 `HERD_ROCM_MOE_DOWN_R4_SC` 单列实验（严格 0-ULP，但明确淘汰）

- **语义**：新核 `imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel` 是现行双列 LV64 down 的完整克隆，只改变 CTA 归属：每 CTA 只计算一个 64 行块，派发 `grid.x` 由 `n_embd/128` 扩为 `n_embd/64`；路由与整行量化、`dp4a` 乘积顺序、四路整数归约、整数 `sd` 公式、唯一浮点乘法及每输出恰一次的写入索引均逐字不变，故严格 0-ULP。远端文件备份为 `.71:/tmp/bak_down_sc_20261222`，修改后 MD5 `87ed10d59496e4112991f5b4e07eeaca`。
- **ELF 正确配对（`gfx1030`，YAML 按键排序须注意 `.group_segment_fixed_size` 位于 `.name` 之前）**：现行 28 开关命中的 SC 两实例均为 `VGPR=36/LDS=2240B/private=0/VGPR·SGPR spill=0`，`SGPR` 分别为 `48/30`；对应旧双列现行实例为 `VGPR=55/52`。单列确实显著降寄存器，但下述端到端结果证明降 VGPR 本身不构成收益证据。
- **四臂 ABBA（`.71:/tmp/down_sc_abba_results.json`，28 开关栈，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`）**：

  | 臂（DOWN_R4_SC） | verify | avg_beat | draft | commit | tail_verify |
  |---|---:|---:|---:|---:|---:|---:|
  | ctrl_r1（0） | 9.488 | 10.693 | 0.803 | 0.402 | 8.385 |
  | opt_r1（1） | 9.633 | 10.684 | 0.754 | 0.297 | 8.653 |
  | opt_r2（1） | 9.660 | 10.705 | 0.751 | 0.293 | 8.387 |
  | ctrl_r2（0） | 9.494 | 10.547 | 0.759 | 0.294 | 8.367 |

- **汇总（`opt - ctrl`）**：`verify_ms` ctrl `9.4910 [9.488, 9.494]` vs opt `9.6465 [9.633, 9.660]`，净差 `+0.1555 ms (+1.638%)`；`avg_beat_ms` ctrl `10.6200 [10.547, 10.693]` vs opt `10.6945 [10.684, 10.705]`，净差 `+0.0745 ms`。verify 方向明确变慢，强门失败。

### 5.42 `HERD_ROCM_U4_PQ256_EPI32` PQ256 尾段并行化实验（中性，不晋升）

- **语义边界与严格 0-ULP**：目标为远端 `imma_u4_experts.hip` 的 `imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel`。该核在其后的 `opt_v1536` 核定义前闭合；补丁特意以 `opt_v1536` 的定义行为克隆/编辑边界，避免尾段锚点跨过 opt 核误改 `v1536`。旧尾段只用 `tid<8` 的 8 条线程，每条线程对同一输出列串行计算最多四行；EPI32 改为 32 条线程并以 `tid=ri*8+col` 每线程单算一个 `(ri,col)`。激活归约结果 `sr_a` 的四项求和顺序、`w_scales/w_sums/x_scales/x_sums` metadata 地址、整数 `sd` 公式、唯一浮点乘法与 `y` 索引全同，故严格 0-ULP。远端备份为 `.71:/tmp/bak_pq_epi32_20261222`，修改后文件 MD5 `5e6ce2085ff54f32585cd9e1f5ba968c`。
- **ELF 正确配对（`gfx1030`）**：从 `imma_u4_experts.hip.o` 解出的默认 `EPI32=0` 与 `EPI32=1` 实例均为 `VGPR=34/SGPR=30/LDS=8704B/private=0/VGPR·SGPR spill=0`；新尾段未改变寄存器、LDS 或私有内存。
- **四臂 ABBA（`.71:/tmp/pq_epi32_abba_results.json`，28 开关栈，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`）**：

  | 臂（PQ256_EPI32） | verify | avg_beat | draft | commit | tail_verify |
  |---|---:|---:|---:|---:|---:|---:|
  | ctrl_r1（0） | 9.486 | 10.538 | 0.751 | 0.301 | 8.294 |
  | opt_r1（1） | 9.506 | 10.671 | 0.782 | 0.384 | 8.350 |
  | opt_r2（1） | 9.501 | 10.577 | 0.766 | 0.310 | 8.397 |
  | ctrl_r2（0） | 9.507 | 10.572 | 0.764 | 0.301 | 8.375 |

- **汇总（`opt - ctrl`）**：`verify_ms` ctrl 均值 `9.4965 [9.486, 9.507]` vs opt `9.5035 [9.501, 9.506]`，净差 `+0.0070 ms (+0.074%)`，opt 狭窄区间完全落入 ctrl 区间；`avg_beat_ms` ctrl `10.5550 [10.538, 10.572]` vs opt `10.6240 [10.577, 10.671]`，净差 `+0.0690 ms`，但主要受 `opt_r1` 的 `draft=0.782/commit=0.384` 偏高污染，不能反推出稳定退化。主指标 verify 已足以判为中性；`tail_verify_ms` ctrl 均值 `8.3345` vs opt `8.3735`（`+0.0390 ms`）仅为 2-beat 尾拍，不作主裁决。
- **裁决**：正确性通过但无可测收益，`HERD_ROCM_U4_PQ256_EPI32` 保持默认 `OFF=0`，**不晋升**；PQ256 尾段的 8 线程串行不是当前端到端瓶颈，不得再以简单扩大 epilogue 线程数重提。现行正式栈仍为 §5.40 的 28 开关基线不变。

### 5.43 `HERD_ROCM_MOE_GU_R4_EPI2` GU 尾段双 lane 实验（明确淘汰）

- **语义边界与严格 0-ULP**：远端以独立克隆核 `imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_epi2_kernel` 实现，不改现行普通 LV64 核。HIP 下 `u4_reduce4_u32_pair_smem` 的两次 `__shfl_xor_sync` 使对齐四 lane 在归约后都持有相同本 half 完整偏和；尾段保留 `half==1` 写 `sp_g_sep/sp_u_sep` 与既有屏障，`k4==0` 写偶数 `mi=0,2`，`k4==1` 写奇数 `mi=1,3`。非 HIP 归约仅 `k4==0` 有完整值，故回退为单 lane。`PF_META` 预取仍仅由 `k4==0` 执行；`k4==1` 的 pf 寄存器未赋值，尾段改为按同一 `row` 直读 `wg_sum/wu_sum/wg_sc/wu_sc`。每个输出的 `dg/du` uint32 模加、整数 `sd`、clamp、sigmoid、浮点乘法与输出索引逐字不变，且每个 `(slot,row)` 仍恰写一次，故严格 0-ULP。远端备份为 `.71:/tmp/bak_gu_epi2_20261222`，修改后文件 MD5 `418e12a5600e286f62e6b5855ddb6dd4`。
- **ELF 正确配对（`gfx1030`，YAML 按键排序须注意 `.group_segment_fixed_size` 位于 `.name` 之前）**：现行栈命中的 EPI2 实例 `<true,false,false,true>` / `<false,false,false,true>` 均为 `VGPR=64`，`SGPR` 分别为 `58/33`，`LDS=9344B/private=0/VGPR·SGPR spill=0`；默认普通核同模板实例均为 `VGPR=64`，`SGPR` 分别为 `54/30`。新核未越过 64-VGPR 硬门，但资源合规并不构成性能收益。
- **四臂 ABBA（`.71:/tmp/gu_epi2_abba_results.json`，正式 28 开关栈，全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`）**：

  | 臂（GU_EPI2） | verify | avg_beat | draft | commit | tail_verify |
  |---|---:|---:|---:|---:|---:|---:|
  | ctrl_r1（0） | 9.465 | 10.520 | 0.751 | 0.304 | 8.392 |
  | opt_r1（1） | 9.563 | 10.630 | 0.767 | 0.300 | 8.356 |
  | opt_r2（1） | 9.539 | 10.598 | 0.752 | 0.306 | 8.323 |
  | ctrl_r2（0） | 9.502 | 10.571 | 0.766 | 0.303 | 8.620 |

- **汇总（`opt - ctrl`）**：`verify_ms` ctrl 均值 `9.4835 [9.465, 9.502]` vs opt `9.5510 [9.539, 9.563]`，净差 `+0.0675 ms (+0.712%)`，区间分离且 opt 整体更高；`avg_beat_ms` ctrl `10.5455 [10.520, 10.571]` vs opt `10.6140 [10.598, 10.630]`，净差 `+0.0685 ms`，同样完全不重叠且方向更慢。`tail_verify_ms` 虽由 ctrl 均值 `8.5060` 降至 opt `8.3395`，但仅为 2-beat 尾拍，不能覆盖 20-beat 主指标的明确退化。
- **裁决**：`HERD_ROCM_MOE_GU_R4_EPI2` **明确淘汰**，保持默认 `OFF=0`，不纳入 §5.40 的 28 开关基线。双 lane 分工没有减少 sigmoid 操作数、输出字节、权重字节或 `dp4a` 总量，反而增加活跃 lane、第二组 metadata 直读与 SGPR 压力。除已晋升的 GR down EPI64 外，近轮 epilogue/lane 并行化信号总体为中性或负（PQ EPI32 中性、GU EPI2 明确负），后续不得再以简单扩大 epilogue lane 数或拆分 emit 为由重复投入；剩余缺口转结构性大杠杆。

### 5.44 28 开关栈 `rocprofv3` 重剖面（旧路径，漏归约证据见 §5.54）

- **证据文件**：新 trace 为 `.71:/tmp/prof_r4_28sw/r4_kernel_trace.csv`（37M），分析为 `.71:/tmp/prof_r4_28sw/analysis.json`（315K）与 `.71:/tmp/prof_r4_28sw/family_compare.txt`，运行与分析脚本分别为 `.71:/tmp/run_rocprof_r4_28sw.py`、`.71:/tmp/analyze_rocprof_28sw.py`；旧对照为 `.71:/tmp/prof_r4_24sw/r4_kernel_trace.csv`（36M）。28 开关口径沿用 §5.40：26 开关 + `HERD_ROCM_MOE_GU_R4_PF_META=1` + `HERD_ROCM_GR_DOWN_EPI64=1`；剖面运行时 KL 探针显式关闭，单轮 `b2_long_2016`、`max-new=32`、`P2P=0` / `GRAPH=1` / `PLE_OUTSIDE=1`。运行收尾为 `No KFD PIDs currently running`；runner 在等待外层退出时曾超 60s，但 stderr 已含 engine `exit code 0` 且 `rocprofv3` 已完成 output generation/finalization，故 trace 作为完整剖面证据采纳。该运行的 profiler `verify=17.413 ms` 是插桩墙钟，**不得**与无剖面基准或 §5.40 映射基线混比。
- **稳态窗定义**：最后一次 `allreduce_bulk` prefill kernel 之后，取三卡 `GridX=1024` 的 `sym_tp3_allreduce_perrow_fp16` marker 对齐窗口；窗口从三卡首 marker 的最早 `Start` 到末 marker 的最晚 `End`，窗口内每卡 marker 均恰为 `800`。有效 beat 由“跨三卡的 40-marker 周期中位数”折算：`effective_beats = span / median(period40)`。AR 只作边界与周期标记，不进入 non-AR 热点排名，避免把 spin 等待放大误作计算耗时。新栈为 `span=391.650 ms`、`period=19.082 ms`、`effective_beats=20.524`；旧 24sw 为 `span=412.074 ms`、`period=20.082 ms`、`effective_beats=20.519`。
- **三卡 non-AR 忙时（`ms/beat`；仅窗口内 non-AR kernel 时长之和除以 effective beats）**：新栈 `Agent 1=6.670`、`Agent 2=6.674`、`Agent 3=7.905`；旧 24sw 分别为 `6.849`、`6.826`、`8.653`，慢卡仍为 Agent 3。新栈 Agent 3 分别比 Agent 1/2 多 `1.235/1.231 ms/beat`，但这是 profiler 内核忙时汇总而非无剖面 `verify_ms`，不可当作端到端净收益。新栈 Agent 1/2 的前六名均为 GU、finish_up、GR down、PQ opt、MoE down、Router，顺序与 Agent 3 近似，仅 PQ 在 Agent 3 更重，故以下用慢卡 Agent 3 判断剩余池子。
- **新栈 Agent 3 Top10（`ms/beat`，含主实例资源）**：

  | # | 核 | `ms/beat` | `us/call` | calls | VGPR | LDS | Grid |
  |---:|---|---:|---:|---:|---:|---:|---|
  | 1 | `imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel<false>` | 0.908 | 11.65 | 1599 | 40 | 8704B | `65536/147456/98304 x1x1` |
  | 2 | `imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<true,false,false,true>` | 0.872 | 22.39 | 799 | 64 | 9728B | `4096x33x1` |
  | 3 | `imma_gr_finish_up_128cta_rN_kernel<4,...>` | 0.814 | 10.33 | 1617 | 48 | 2560B | `32768x1x1` |
  | 4 | `imma_gr_down_prequant_rN_kernel<4,...,true>`（EPI64） | 0.641 | 8.14 | 1617 | 40 | 9728B | `4352x4x1` |
  | 5 | `imma_u8_router_shgate_fast_rN_kernel<true,4,true,false>` | 0.581 | 14.92 | 799 | 72 | 8704B | `8192x1x1` |
  | 6 | `imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<true,true,false>` | 0.552 | 14.18 | 799 | 56 | 2560B | `4096x33x1` |
  | 7 | `gdn_state_seqs_kernel<4>` | 0.320 | 10.95 | 600 | 48 | 0B | `49152x2x1` |
  | 8 | `herd_attn_value_s32_hsplit_u4_0ulp_kernel<3>` | 0.291 | 13.62 | 438 | 32 | 0B | `2048x8x2` |
  | 9 | `fast_quant_compact_u8_kernel<false>` | 0.281 | 3.02 | 1911 | 48 | 512B | `1024x1x1` |
  | 10 | `herd_attn_score_d256_k4_0ulp_kernel<6>` | 0.258 | 12.10 | 438 | 64 | 0B | `16384x1x1` |

- **与旧 24sw 的可比边界**：同口径窗口、marker 数与折算仍只说明 profiler 内各核忙时的相对分布；两轮是独立 profiler 运行，跨运行频率/扰动和已晋升开关的实例改名都会污染绝对差，不能把差值直接当作单开关因果收益。只有同轮 ABBA 的相对差可作晋升证据。特别是 PQ 在新栈被 demangle 为 `opt_kernel<false>`、旧栈为无模板后缀，自动按 kernel 全名相减会伪造一正一负大差；手工合并同名后，Agent 3 的 PQ 为 `0.973 -> 0.908 ms/beat`（名义 `-0.065`），finish-up 族为 `1.023 -> 约 0.839`、GU 为 `0.926 -> 0.872`、MoE down 为 `0.593 -> 0.552`。上述 profiler 跨运行差不得替代单因素因果归因。新慢卡前三名仍是 PQ、GU、finish_up，说明 27/28 开关晋升后主热点没有切换出一个可独立切除的大模块。
- **候选排序与上界裁决**：
  1. **GR prep dedup 的 256T combine 几何复验（第一名，但仅边际）**：28 栈 Agent 3 的 `imma_gr_prep_norm_quant_kernel` 族仍约 `0.356 ms/beat`，理论上可去四流 combine 的重复计算；但现行 64T dedup 已有四臂 ABBA `+0.0950 ms` 负结论，唯一新变量是把独立 combine 改为 256T 几何且严格保持 `fmaf` 串行顺序。它必须按边际候选管理，净期望只能保守记在 `0.05 ms/beat` 以下量级；同轮 ABBA 不过强门即关闭。
  2. **PQ256 持久激活复用（低于 `0.05 ms/beat` 量级）**：Agent 3 的 PQ 池子最大（`0.908 ms/beat`、约 `77.9 calls/beat`），但持久化不减少权重字节与 `dp4a` 总量，至多省同层激活的重复装载和核尾延迟，静态上限约每 call `0.2-0.7 us`、折算约 `0.016-0.055 ms/beat`；还必须先证明同一 `x_u32` 在 graph replay 内跨调用不变、激活驻留不被覆盖、尾行每次正确重装。证据不足时不能把整个 PQ 池子当可回收上限。
  3. **Router Phase3 尾段并行（低于 `0.05 ms/beat` 量级）**：Router 在 Agent 3 为 `0.581 ms/beat`、799 次，但现行核已是量化 + 1-pass GEMV；把仅 `tid<8` 的尾段改为行并行的乐观收益约 `0.008-0.020 ms/beat`，且其后有 last-CTA Top-8 的 `threadfence + atomicAdd`，时序与资源风险高于收益。它与已证负的 `ROUTER_R4_SN` 不同，但仍只能作边际叠加候选。
- **裁决**：28 栈重剖面**未发现**可信的单项 `>= 0.10 ms/beat`、低风险且严格 0-ULP 的结构杠杆。当前不能用 profiler 跨运行差、慢卡忙时汇总或单个大池子宣称已补 `0.12875 ms` 缺口；正式栈仍为 §5.40 的 28 开关与映射估算 `verify=9.48875 ms`，不据本节更新基线。后续若继续性能投入，只能从边际候选择一做同轮强门验证；若要形成大缺口证据，仍需跨阶段/跨层的新因果设计，不能继续围绕尾段 lanes、单列或热 metadata 预取重复投入。

### 5.45 `HERD_ROCM_GR_PREP_DEDUP_256` GR prep dedup 256T 内部对照（淘汰）

- **语义与口径边界**：既有 dedup 把独立 combine 从 `imma_gr_prep_norm_quant_kernel` 的四个 `ks` CTA 中拆出，先只写一次 `comb_buf`，随后 prep 仍逐流执行 RMSNorm 与量化，故屋顶只能计 combine 段，不能把整段 GR prep 时间算作可回收收益。256T 模板对每个输出元素保持与旧路径相同的 `fo*sgv` 初值和按 `k` 顺序串行 `fmaf`，浮点加法次序及输出索引不变；仅改变线程到输出元素的映射，故严格 0-ULP。历史 64T dedup 曾净退化 `+0.0950 ms`，这次只检验 combine 几何是否是可挽回变量。
- **四臂 ABBA（`.71:/tmp/gr_prep_dedup256_abba_results.json`，全部四臂 `HERD_ROCM_GR_PREP_DEDUP_MOE=1`，只切换 `HERD_ROCM_GR_PREP_DEDUP_256`；全部 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`）**：

  | 臂（DEDUP_256） | verify | avg_beat | draft | commit | tail_verify |
  |---|---:|---:|---:|---:|---:|---:|
  | ctrl_r1（0，64T） | 9.620 | 10.691 | 0.775 | 0.296 | 8.457 |
  | opt_r1（1，256T） | 9.597 | 10.660 | 0.761 | 0.303 | 8.426 |
  | opt_r2（1，256T） | 9.607 | 10.676 | 0.762 | 0.307 | 8.421 |
  | ctrl_r2（0，64T） | 9.612 | 10.667 | 0.755 | 0.300 | 8.478 |

- **汇总（`256T - 64T`）**：`verify_ms` ctrl 均值 `9.6160 [9.612, 9.620]` vs opt `9.6020 [9.597, 9.607]`，净差 `-0.0140 ms (-0.146%)`，区间间隔仅 `0.0050 ms`，未达到强门要求的净收益幅度；`avg_beat_ms` ctrl `10.6790 [10.667, 10.691]` vs opt `10.6680 [10.660, 10.676]`，净差 `-0.0110 ms` 且区间重叠。故本轮**未过强门**：256T 只把已证负的 dedup 内部实现略微改快，不足以证明它能胜过正式 28 栈的 `DEDUP_MOE=0` 路径。
- **资源证据边界**：本次复核的结果文件不包含 ELF 字段，不能据此写出新旧模板的 VGPR/private/scratch/spill 数值或声称资源硬门已由本节复核；性能淘汰结论不依赖这些未在此处留存的资源数值。
- **裁决**：四臂均为 `DEDUP_MOE=1`，而正式 28 开关基线为 `DEDUP_MOE=0`，所以本节只是 dedup 路线内部的 256T-vs-64T 对照，**不是相对 28 开关栈的晋升证据**。`HERD_ROCM_GR_PREP_DEDUP_256` 保持默认 `OFF=0` 并**淘汰**，不再进入与正式 28 栈的直接 ABBA；§5.40 的 28 开关配置及映射估算 `verify=9.48875 ms` 均不变。

### 5.46 正式 KL 三配置对照（因果覆盖不完整，全词表门未过）

- **脚本与指纹**：正式脚本为 `.71:/home/kunweiz/tp3_p2p_bench/run_kl_causal_compare.py`，MD5 `1121d9c9c32c2e27e4f72aee8eeed7df`；被测二进制 `.71:/home/kunweiz/PolyStrataHerd-rocm/build/rocm-gfx1030/upstream/strata-poly`，SHA256 `1d1a035333cedba3a919e73b7062e36e3ea843e44187ea7de10b3a534ce13d90`。输出位于 `.71:/tmp/kl_causal_compare/20261222T054406Z-bd8868a7/`，`summary.json` 的 schema 为 `kl-causal-compare/v1`，`fixed_env_sha256=bd8868a745b299da014c099ab3c1e3d124e20ae0a7ef40c5efdee8c0d4ebbb78`；三份源码 MD5 为 `seams.cpp=6a6cdcc4d3cdc5980444c8b7623911b1`、`musa_sym_tp3.hip=e8b12e8030eb899ebd0ae5c79bc02fe0`、`musa_sym_tp3.hpp=a51553850d54637edb514728fec33803`。
- **六进程与卫生条件**：`ctrl`、`sb2`、`sb2_exp_rot` 三配置各运行一次因果阶段与一次全词表 KL 阶段；六个进程均为 `rc=0`、非 timeout、无 errors，且逐进程前后均为 `No KFD PIDs currently running`。因果阶段每配置解析出 `2844` 条 `[kl-causal] v=1` 记录；KL 阶段每配置均为 `32` 个 top steps、`dump_rows=32`，三份 `logits_f32.bin` 均为 `31,784,960` B，与 `32 × 248320 × 4 B` 一致。整体 `hygiene.all_processes_ok=true`，但进程卫生合格不等于因果覆盖或 KL 门通过。
- **因果探针覆盖与 `first_divergence=null` 的边界**：三配置的记录覆盖 rank `0/1/2` 与 layer `0..39`；每 rank 均为 `router_in/router_out/shared_partial/routed_partial=120`、`ar_local_pre/ar_post=234`，且 `skipped_capture_lines=0`、`duplicate_key_count=0`、无 malformed lines。可是预先声明的主分析过滤口径要求 `rows=1024`，三配置的 `rows1024_records` 都是 `0`、L0/L1 合计缺 `36` 项（`3 rank × 2 layer × 6 phase`）；实际 `rows` 分布只见每配置 `511:684`、`512:684`、`1023:1476`。因此 `first_divergence.json` 中 `sb2_vs_ctrl`、`sb2_exp_rot_vs_sb2`、`sb2_exp_rot_vs_ctrl` 三组均为 `null`，且 `causal_localized=false`。这里的 `null` 只能表示**覆盖不完整、尚未定层**；因为主分析样本为空，它不能证明三配置无分叉，更不能用来支持任何一层已排除。
- **全词表 KL（唯一数值验收口径）**：ref 固定为同轮 `ctrl` 的全词表 logits，方向为 `KL(ctrl||candidate)`，共 32 步、词表 `248320`；正式门为 `full_kl_mean <= 0.01`、`full_kl_max <= 0.1`、`top1_agree >= 0.95`。

  | candidate（ref=`ctrl`） | full KL mean | full KL max（step） | top1 agree | pass_gate |
  |---|---:|---:|---:|---:|---:|
  | `sb2` | `0.0307047` | `0.1660022`（6） | `0.9375` | `false` |
  | `sb2_exp_rot` | `0.0341603` | `0.1600683`（5） | `1.0000` | `false` |

  `sb2` 的 mean、max 与 top1 三项均未过；`sb2_exp_rot` 虽 top1 全中，但 mean 与 max 仍未过。顶层裁决为 `kl_pass=false`、`overall_pass=false`，故**正式 KL 门未过**。
- **legacy top-32（单列辅证，不参与正式门）**：`sb2` 的 `kl_shared_mean=0.0268982`、`kl_shared_max=0.1518664`、top1 `0.9375`；`sb2_exp_rot` 的 `kl_shared_mean=0.0306960`、`kl_shared_max=0.1578718`、top1 `1.0000`。该历史 top-32 shared-set 近似明确标记 `participates_in_gate=false`，不得与上表的全词表 KL 混称或互换。
- **裁决**：两候选的全词表 KL 均未过门。原因果样本行坐标与首分叉判读分别在 §5.49、§5.54 更正；该测试不能证明双槽 R4 验证正确。

### 5.47 PQ256 TB2 双输出块激活复用实验（严格 0-ULP，明确淘汰）

- **语义**：新开关为独立克隆核；激活 `sx` 只装一次，每个 CTA 顺序处理两相邻 8 列块，每个输出的 `dp4a` 顺序、整数归约与浮点公式逐字不变，因此严格 0-ULP。
- **ELF（`gfx1030`）**：默认实例 `VGPR=34/SGPR=30/LDS=8704B/private=0/VGPR·SGPR spill=0`；MT 实例 `VGPR=38/SGPR=36/LDS=8704B/private=0/VGPR·SGPR spill=0`。
- **四臂 ABBA（`.71:/tmp/pq_mt2_abba_results.json`，正式 28 开关栈仅切 `HERD_ROCM_U4_PQ256_MT`，四臂均 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`）**：

  | 臂（TB2） | verify | avg_beat | draft | commit | tail_verify |
  |---|---:|---:|---:|---:|---:|---:|
  | ctrl_r1（0） | 9.515 | 10.596 | 0.773 | 0.308 | 8.353 |
  | opt_r1（1） | 10.119 | 11.214 | 0.811 | 0.284 | 8.347 |
  | opt_r2（1） | 10.041 | 11.097 | 0.752 | 0.304 | 8.359 |
  | ctrl_r2（0） | 9.506 | 10.570 | 0.760 | 0.304 | 8.304 |

- **汇总（`opt - ctrl`）**：`verify_ms` ctrl 均值 `9.5105`，opt 均值 `10.0800`，净差 `+0.5695 ms (+5.99%)`；`avg_beat_ms` ctrl 均值 `10.5830`，opt 均值 `11.1555`，净差 `+0.5725 ms (+5.41%)`。
- **裁决**：PQ256 TB2 明确淘汰，`HERD_ROCM_U4_PQ256_MT` 保持默认 `OFF=0`，不更新正式 28 开关配置及映射估算 `verify=9.48875 ms`。串行双 tile 的延迟隐藏损失远高于激活装载收益，不再顺手试 TB4。

### 5.48 GU MT2 双行块复用实验（ELF 硬门淘汰，未跑 ABBA）

- **语义与实现形态**：独立克隆现行普通 LV64 GU 核；route/dedup、s_ti 发布与 `sx` 激活装载只做一次，grid 由 16 改为 8，每个 CTA 以 tile 循环顺序处理两个相邻 32-row 输出块。每 tile 重算权重指针与 PF_META 寄存器、清零累加器，并逐字复用原 dp4a 顺序、shuffle 归约、split-K `sp` 写入、尾部屏障与 half0 的 `ag+sp_g/au+sp_u` emission；每 tile 末尾另加全 CTA 屏障，防止下一 tile 覆盖 `sp`。禁止各 half 独立 emit（会丢半 K），数值设计严格 0-ULP。
- **ELF 正确配对（`gfx1030`，YAML 按键排序须注意 `.group_segment_fixed_size` 位于 `.name` 之前）**：普通 PF_META 真/假实例均 `VGPR=64/LDS=9344B`；MT 真实例 `VGPR=73/SGPR=58/LDS=9344B`，MT 假实例 `VGPR=71/SGPR=34/LDS=9344B`；四者 private 与 VGPR/SGPR spill 均为 0。
- **硬门裁决**：.71 上的 `/tmp/run_gu_mt2_abba.py` 已备，但新核 MT 两实例 `VGPR=73/71` 均超过 `<=64` 的预设硬门，故按规则**未运行 ABBA**，无结果文件为有意。当前克隆形态淘汰，`HERD_ROCM_MOE_GU_R4_MT2` 保持默认 `OFF=0`，不更新正式 28 开关基线；未来只有先压回 `VGPR<=64` 且 private/spill 全 0，才可重议。
- **远端源码记录**：`imma_u4_experts.hip` MD5 `4e5e6e86f866a0e501263c6d2102da91` → `0fa08d224e747d5c64d7009153614283`；备份为 `.71:/tmp/bak_gu_mt2_20261222/imma_u4_experts.hip`。

### 5.49 KL 因果坐标修复与离线重分析（首分叉判读已由 §5.54 更正）

- **坐标根因**：验收脚本误把 `1024` 个 prompt token 等同于 MoE `rows=1024`，主分析按 `rows==1024` 过滤，导致 §5.46 的覆盖计为 0。实际上 1024-token 正文以 `total_rows=1023` 进入层计算，bulk 路径再按 `512 + 511` 分块；这不是探针记录丢失。修复后保留原始 `chunk_rows/local_row`，并新增 `total_rows`、`chunk_index`、`chunk_offset` 与 `global_row`；主分析目标改为 `total_rows=1023`、全局样本行 `{0, 511, 1022}`。三配置 8,532 条记录全部保留（分布 `1023:4428`、`512:2052`、`511:2052`），且 L0/L1 覆盖完整（每配置 `total_rows=1023` 记录 2,844 条）。
- **脚本与备份**：正式脚本 `.71:/home/kunweiz/tp3_p2p_bench/run_kl_causal_compare.py` 的 MD5 为 `1121d9c9c32c2e27e4f72aee8eeed7df` → `bf8f98b0ea702eeb489d2a7290cb4d0c`，备份为 `.71:/tmp/bak_kl_causal_compare_20261222/run_kl_causal_compare.py`；自测 `29 checks PASS`。对既有正式运行 `.71:/tmp/kl_causal_compare/20261222T054406Z-bd8868a7/` 仅离线执行 `--reanalyze`，新增 `summary.reanalyzed.json` 与 `first_divergence.reanalyzed.json`；原 `summary.json`、`first_divergence.json` 与 `causal_records.jsonl` 的 MD5 保持不变，且重分析中的 `full_vocab_kl` 与原结果深度逐值相等，未运行 GPU。
- **旧比较器误判**：L1 row 0 的 `router_in.xn_hash` 确有差异，但不是 `sb2` 对 `ctrl` 的首个可见输出差异。`sb2_exp_rot` 对 `sb2` 的 `slot=(0,234)` 从 rank 2 移到 rank 1，两侧哈希均为 `0x5491f157853f63e6`，不能判为专家计算不同。
- **全词表 KL（重分析逐值不变，仍未过门）**：

  | candidate（ref=`ctrl`） | full KL mean | full KL max（step） | top1 agree | pass_gate |
  |---|---:|---:|---:|---:|
  | `sb2` | `0.030704659097188308` | `0.1660022088202105`（6） | `0.9375` | `false` |
  | `sb2_exp_rot` | `0.034160252230977` | `0.1600682718792249`（5） | `1.0000` | `false` |

- **裁决**：行坐标修复恢复了样本覆盖，不等于完成数值归因。全词表 KL 结论与 §5.46 不变（`kl_pass=false`、`overall_pass=false`）。

### 5.50 `HERD_ROCM_LMHEAD_R4_OPT` 四臂 ABBA（明确淘汰）

- **源码与派发**：旧版 `imma_u4_experts.hip:17359-17370` 按 `HERD_ROCM_LMHEAD_R4_OPT` 在 `imma_u3_g256_dense_r4_32row_argmax_kernel` 与 `_opt_kernel` 之间选择，不由 `PF_META` 控制。候选前移只读 `w_meta[w_slot]` 并更改循环展开，不改变源码中的整数累加、浮点顺序、屏障、argmax 并列规则和写回集合。远端 `imma_u4_experts.hip` MD5 `0fa08d224e747d5c64d7009153614283`，被测二进制 `strata-poly` MD5 `214869dba9144cccd0fcf966b3a65266`；脚本与结果分别为 `.71:/tmp/run_lmhead_r4_opt_abba.py`、`.71:/tmp/lmhead_r4_opt_abba_results.json`，脚本断言 ctrl/opt 两环境 `ENV_DIFF_ASSERT=['HERD_ROCM_LMHEAD_R4_OPT']`。
- **四臂 ABBA（正式 28 开关栈仅切 `HERD_ROCM_LMHEAD_R4_OPT`，四臂均 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`，收尾 `No KFD PIDs currently running`）**：

  | 臂（LMHead opt） | verify | avg_beat | draft | commit | tail_verify |
  |---|---:|---:|---:|---:|---:|
  | ctrl_r1（0） | 9.501 | 10.572 | 0.775 | 0.296 | 8.357 |
  | opt_r1（1） | 9.736 | 10.903 | 0.871 | 0.296 | 8.543 |
  | opt_r2（1） | 9.747 | 10.893 | 0.855 | 0.291 | 9.451 |
  | ctrl_r2（0） | 9.521 | 10.578 | 0.754 | 0.302 | 8.622 |

- **汇总（`opt - ctrl`）**：`verify_ms` ctrl 均值 `9.5110 [9.501, 9.521]` vs opt `9.7415 [9.736, 9.747]`，净差 `+0.2305 ms (+2.42%)`；`avg_beat_ms` ctrl `10.5750 [10.572, 10.578]` vs opt `10.8980 [10.893, 10.903]`，净差 `+0.3230 ms (+3.05%)`。四臂卫生条件全过，但两指标均向慢侧分离，强晋升门失败。
- **裁决**：源码等价不等于性能有益。当前 LMHead opt 克隆明确淘汰，`HERD_ROCM_LMHEAD_R4_OPT` 保持默认 `OFF=0`，无须第二轮复验，不更新正式 28 开关配置及映射估算 `verify=9.48875 ms`，不得据此更新 §5.40 基线。

### 5.51 `HERD_ROCM_ROUTER_FUSE_TOP8` 四臂 ABBA（关闭融合明确退化）

- **解析器与派发**：开关解析器位于远端 `imma_repack.hip:15229-15238`，未设置/空/`1=true`，`0=false`，非法值 `FATAL+abort`；派发 gate 位于 `:15297`。旧 28 开关栈未显式设置该开关，故实际默认 `1`。远端 `imma_repack.hip` MD5 `7d7c71f9bfe25fc9103e831135df479a`，被测二进制 `strata-poly` MD5 `214869dba9144cccd0fcf966b3a65266`；脚本 remote MD5 `904098199227da7eecbdec73898a97c4`，脚本断言 ctrl/opt 两环境 `ENV_DIFF_ASSERT=['HERD_ROCM_ROUTER_FUSE_TOP8']`，结果为 `.71:/tmp/router_fuse_top8_abba_results.json`。
- **四臂 ABBA（正式 28 开关栈仅切 `HERD_ROCM_ROUTER_FUSE_TOP8`，四臂均 `rc=0`, `capture_ok=12`, `accept=17/40 (42.5%)`, `toks_eq_ref=true`）**：

  | 臂（Fuse Top8） | verify | avg_beat | draft | commit | tail_verify |
  |---|---:|---:|---:|---:|---:|
  | ctrl_r1（1） | 9.503 | 10.575 | 0.776 | 0.296 | 8.331 |
  | opt_r1（0） | 9.717 | 10.800 | 0.772 | 0.310 | 8.534 |
  | opt_r2（0） | 9.676 | 10.740 | 0.762 | 0.302 | 8.490 |
  | ctrl_r2（1） | 9.499 | 10.563 | 0.752 | 0.312 | 8.320 |

- **汇总（`opt - ctrl`）**：`verify_ms` ctrl 均值 `9.5010 [9.499, 9.503]` vs opt `9.6965 [9.676, 9.717]`，净差 `+0.1955 ms (+2.06%)`；`avg_beat_ms` ctrl `10.5690 [10.563, 10.575]` vs opt `10.7700 [10.740, 10.800]`，净差 `+0.2010 ms (+1.90%)`。四臂卫生条件全过，但两指标区间均完全反向分离，强晋升门失败。
- **裁决**：关闭 Router Top8 融合明确变慢。正式 28 开关继续保持未显式设置（实际默认 `1`），不把显式 `1` 写成新增第 29 开关，不更新正式 28 开关配置及映射估算 `verify=9.48875 ms`，不得据此更新 §5.40 基线。

### 5.52 `HERD_ROCM_ROUTER_R8` rows=4 无派发差异（静态 NO-GO）

- **解析器与唯一消费点**：`HERD_ROCM_ROUTER_R8` 解析器位于远端 `imma_repack.hip:15217-15226`，未设置/空/`1=true`，`0=false`，非法值 `FATAL+abort`。远端现行源码中除该定义外，`hip_r8_on` 的唯一消费点为 `:15345`：只有 `rows >= 5` 才发射 `imma_u8_router_shgate_fast_rN_kernel<SHGATE_BF16, 8>`，grid 为 `dim3(grid_x,(rows+7)/8)`、block 为 256。远端文件 MD5 `7d7c71f9bfe25fc9103e831135df479a`，被测二进制 `strata-poly` MD5 `214869dba9144cccd0fcf966b3a65266`。
- **rows=4 的实际路径**：正式验收的 `rows=4` 不满足 `rows >= 5`，必然进入 `:15363` 的 else；在当前 `HERD_ROCM_ROUTER_R4_OPT=1` 下发射 `imma_u8_router_shgate_fast_rN_kernel<SHGATE_BF16, 4, true>`，`rgrid=dim3(grid_x,1)`、block 为 256。因此，R8 取 0 或 1 时，分支、模板实参、grid 与 block 完全相同。28sw trace 中也只有 R4 与 R2 实例，没有 R8 实例，与这一静态路径结论一致。
- **裁决**：28 栈重剖面中 Router 整核 `0.5809 ms/beat` 只是一切 Router 改造的表面上限；本候选在 `rows=4` 不改变核、权重读取、GEMV 工作量或发射几何，可回收收益严格为 0。因不存在实验自变量，按前置门**未落脚本、未启动 GPU、未运行 ABBA**；不得用四臂环境噪声归因。

### 5.53 TP3 P2P 四臂 ABBA（初始化命中，未见提速）

在 `.71` 旧 28 开关栈上，`bench_b2_serve.py --key b2_long_2016 --max-new 32 --rounds 1` 仅切 `--p2p 0/1`。脚本清除继承的 `HERD_*` 后固定其他开关；`bench_b2_serve.py:100-101` 将参数写入 `HERD_ROCM_SYM_TP3_P2P`。脚本 `/tmp/run_tp3_p2p_abba.py` 的 MD5 为 `b09656b215de97eb59573c71134f1df1`，结果见 `/tmp/tp3_p2p_abba_results.json`。被测 `musa_sym_tp3.hip` 和 `strata-poly` 的 MD5 分别为 `e8b12e8030eb899ebd0ae5c79bc02fe0` 和 `214869dba9144cccd0fcf966b3a65266`。下表时间单位为 ms。

| 臂（P2P） | verify | avg_beat | draft | commit | tail_verify |
|---|---:|---:|---:|---:|---:|
| ctrl_r1（0） | 9.499 | 10.558 | 0.759 | 0.299 | 8.308 |
| opt_r1（1） | 9.511 | 10.552 | 0.748 | 0.293 | 8.558 |
| opt_r2（1） | 9.513 | 10.595 | 0.772 | 0.309 | 8.620 |
| ctrl_r2（0） | 9.505 | 10.563 | 0.763 | 0.295 | 8.600 |

四臂均 `rc=0`、`capture_ok=12`、`accept=17/40`、`toks_eq_ref=true`，退出后无 KFD 进程。两个 A 臂各有一次 `Coherent-Host` 和 `p2p=0`；两个 B 臂各有一次 `BAR2-P2P` 和 `p2p=1`，没有回退。Verify 均值 `9.502 → 9.512`，差 `+0.010 ms`，B 最快仍比 A 最慢多 `0.006 ms`；整拍均值 `10.5605 → 10.5735`，差 `+0.013 ms`，区间重叠。保留 `--p2p 0`。

`musa_sym_tp3.hip:4726-4738,4825-4958` 区分主机一致性邮箱和 `p2p_prefill_*`。BAR2 初始化成功可改变 bulk 路径，但 `:5038-5063,6058-6066,6133-6153` 的逐行 FP16 通信仍使用 `sync_buf_d/sync_flag_d`。本实验既没有将 R4 的逐行通信切到 BAR2，也没有证明这种切换无效。旧 token 流一致不排除所有臂共有的漏归约。

### 5.54 验收勘误：提交、跨卡归约与数值首分叉

**Prefill。** `.71:/home/kunweiz/tp3_p2p_bench/bench_pbm_sb2_exp_rot_pf16.json.stderr` 有 3 轮双槽、6 份串行请求，每份执行 `1024 + 991 = 2015` 行，2016 个输入 ID 的末 token 不在这两块。`run_postboot_matrix.py:16-30,55-70` 仅剔除首请求而非首轮双槽。旧版 `seams.cpp:8746-8771` 在并行提交返回后就停止 `wall_ms` 计时，随后 `tp3_pp_prof_flush()` 才同步事件（`:287-310`）。同 5 份请求的 rank 0 两段 `chunk_gpu` 事件和为 `795.005、795.966、794.178、795.311、796.081 ms`，均值 `795.3082 ms`，比 `794.53 ms` 多 `0.7782 ms`。这只说明计时边界会改变判定，不能用单卡事件和代替三卡同步墙钟。复测应以完整双槽为单位预热，计至三卡最后一块完成，逐请求、逐对报告并另列 TTFT。

**Decode。** §5.44 原始窗口 `[78735820428453, 78736212078096]` 内，三卡各有 800 次 `GridX=1024` 的逐行 attention AR。相邻标记围成 799 个完整区间，末拍最后一层不在窗内。每卡只有 39 次 MoE AR（首层 20、末层 19）；另 760 次 MoE down 后直接进入本地 `imma_gr_prep_norm_quant_kernel<true,false,true>`，没有 TP3 AR+prep。`760 = 20 × 38`，与每拍允许延迟的中间层数一致。

旧 `.71` 的 `seams.cpp:19731-19750,6411-6420` 延迟保存 `tp2_rank=-1, tp3_rank>=0`。U8 路径 `:5848-5853` 只排除 TP2；`:5873-5895` 清掉待合并状态，把不含 rank、ids 和共享专家归属的参数交给本地 GR，成功时跳过 `flush_pending_moe_combine()`。`imma_repack.hip:16033-16036,4754-4804` 只处理本卡分片。应排除所有跨卡待合并项，包括非对称核回退，并与强制立即归约对照：逐卡逐拍核实 40 次 attention 和 40 次 MoE 归约（含等价融合），比对残差、输出和 logits，再无插桩重测。**不能用旧耗时加估计通信税，或用旧达成率推算新的缺口。**

旧版 `seams.cpp:20202-20248,20329-20355` 的 `beats=20` 跳过首拍，仅对 19 拍计时；`accept=17/40` 则覆盖全部 20 拍。`verify_ms` 不含 draft 和 commit，`avg_beat_ms` 也不含最后的异步提交等待。尾段 `beats=2` 仅计 1 拍。整段输出数不能除以这 19 拍的时间来报吞吐。

**分母。** 两项门限保持不变。§5.69 已恢复 PP `322.855 ms` 分解和 Verify 原始 Triad 数据；§1 三卡 D2D 均值 `434.85 GB/s` 是另一项读写合计测试。R4 每 rank 每次 FP16 载荷 `4 × 2048 × 2 = 16384 B`，80 次发布共 `1310720 B`，两对端合计逻辑读取 `2621440 B`，不等于物理链路量。§5.68 核算的是 Verify 逻辑工作量，不能据此推断物理事务及计算、访存和通信的重叠程度。

**KL。** 直接核对 §5.46 的 `causal_records.jsonl`：普通 `plain_f32` 路径的 `ar_post` 输出字段为 `hash`，旧比较器只取 `post_hash`，把双方缺字段误作相等。`ctrl` 对 `sb2` 及 `sb2_exp_rot` 在 **L0 归约后**的全局行 `0、511、1022` 已全部不同；每配置内部三卡一致。以第 0 行为例，`ctrl=0x5d2ec778cea2654f`，两候选均为 `0x1737305314608c49`。L1 路由输入差异只是后续观察。

`sb2` 与 `sb2_exp_rot` 的 L0 三行归约结果相同；L1 同一专家换卡不等于分片数值变化。应按 `(slot, expert)` 比较分片哈希，另记归属。L1 三行的 `bulk_gr_norm.gr_xn_hash` 已不同，例如第 0 行 `0x2ad798786e3d2d1d → 0xa44e11f13642c400`。主机重算的局部和不等于设备实际打包值，不能据此锁定某一次舍入。§5.49 的 32 步、248320 词全词表 KL 数值不变，两候选仍 FAIL；该单行跟随测试不覆盖双槽 R4。以上是对旧证据的勘误，不是修复后的验证结果。

### 5.55 修复延迟合并后：三卡逐拍归约与双槽对照

`PendingMoeCombine::can_fuse_local_gr` 要求 `tp2_rank < 0 && tp3_rank < 0`。U8 和非对称 GR 都不能再用本地融合核消费跨卡分片；专用归约未接管时，先完成跨卡归约再读残差。以下使用修复版 `strata-poly`（MD5 `bdbb30898125f7f7506aa238cb96bcc0`），不是对旧成绩加算通信时间。

**无 profiler 短测。** `.71:/tmp/tp3-reduce.f1LRmGsx/` 下的 `verify_replay.py` 对 `b2_long_2016` 每槽生成 32 个 token。分组列依次为 `SHARED_BAL/EXP_ROT`，组内只切 `HERD_ROCM_AR_GR_PREP`。每次 19 拍，接受数覆盖全部 19 拍，时间均值跳过首拍，仅计 18 拍；`verify` 不含 draft/commit，`avg_beat` 不含末尾异步等待。

| 运行 | 分组 | 归约 | verify（ms） | avg_beat（ms） | 接受数 |
|---|---|---|---:|---:|---:|
| ref | 0/0 | 立即 | 10.001 | 11.093 | 22/38 |
| defer | 0/0 | 延迟 | 10.014 | 11.111 | 22/38 |
| ref28 | 2/1 | 立即 | 10.038 | 11.099 | 21/38 |
| old28 | 2/1 | 延迟 | 10.031 | 11.094 | 21/38 |

两组各自的立即与延迟输出都逐槽匹配 `32/32` 个 token；跨组比较 `defer` 与 `old28`，两槽共同前缀只有 **5、2** 个 token。按 §5.54 的工作模型，`defer` 为 `7.488 / 10.014 ≈ 74.78%`，并非完整解码吞吐或已证物理达成率。单轮差异不作提速结论。

**单独核对通信。** `three_card/trace/` 在 `defer` 配置下用 rocprofv3 采集。按卡和启动时间排序，以输出头分隔，排除没有 R4 工作的空段。三卡各 19 个完整拍，全部严格按 `(Attention AR → MoE down → MoE AR) × 40` 执行，每卡三类各 760 次。轨迹输出与 `ref` 一致，插桩计时未入表。五次均 `rc=0`、`capture-ok=6`，各次退出后无 KFD 进程。见 `three_card.log` 和 `three_card/<运行名>/{config,result}.json`。

**精度边界。** §5.46 原始运行目录的 `summary.reanalyzed.v2.json` 按路径区分 `hash` 与 `post_hash`，将归属和数值分开。两个候选对 `ctrl` 的首个采样差异均在 L0 `plain_f32` 归约后；`sb2_exp_rot` 对 `sb2` 则在 L1 `bulk_gr_norm` 输出，非专家换卡本身。与原始 `summary.json` 的 `full_vocab_kl` 逐值相同，仍未过门。此次组内 token 一致和归约次数正确，均不能替代新二进制双槽残差与全词表 logits 对照。

### 5.56 修复版 ctrl 分组：每卡工作量与通信载荷

沿用 §5.55 的 `0/0`，每拍 Verify 为两槽各两行（R4），Prefill 为每请求 `P=2015` 行，末 token 单独求 logits。表中 B 是字节，Gop、Top 分别以 `10^9`、`10^12` 计，1 MAC 折算 2 op。**权重按每个投影涉及的数据只取一次计**，不计分配尾部、少量向量及反复载入；这不是 DRAM 计数，也不是把 GGUF 文件大小除以三。

| 参数或工作量 | rank 0 | rank 1 | rank 2 |
|---|---:|---:|---:|
| GDN 的 v 头 / QSA 的 q 头 / KV 头 `v/h/k` | 10/6/1 | 10/4/2 | 12/6/1 |
| 共享专家范围 / 路由余数 / 每层本卡专家数 `b` | 低 256 / 1 / 85 | 高 256 / 2 / 85 | 不合入 / 0 / 86 |
| 全词表 / 草稿前缀本地行 `V/D` | 82816/43712 | 82816/43712 | 82688/43648 |
| R4 主干及输出头，不含路由专家（B） | 730436608 | 725152768 | 761975808 |
| R4 主投影，不含路由专家（Gop） | 8.40539 | 8.23761 | 8.90857 |
| 每请求 Prefill 投影，含草稿存储支、不含路由专家（Top） | 3.69133 | 3.61105 | 3.69199 |
| 每槽递归状态 `R`（B） | 20877312 | 20877312 | 24993792 |
| 每请求新增 FP16 KV，含草稿（B） | 22696960 | 45393920 | 22696960 |

**重排权重。** 记 `E=2048, H=4E, c=128v, q=256h`。按输入列 `i`、计入的输出行 `o`，`W4(i,o)=(i/2+8)o`，`W8(i,o)=(i+8)o`，每行含 8 B 元数据；U3 头每行 `8×(96+4)=800 B`。R4 表中权重按以下分项相加：

- 30 层 GDN，每层 `W4(E,3c)+W4(c,E)+W8(E,64)`；10 层 QSA，每层 `W4(E,2q)+W4(q,E)+2W8(E,256k)+W8(E,512)+W8(E,128)`。KV 头在分片边界有重复。
- `G(o)=W8(H,o)+W8(256,H)`。80 套 GR 加输出 GR 为 `80G(272)+G(256)`；带注入的 down 逻辑 260 行、分配 320 行，R4 启动 17 个 16 行块。另加 `40×[W8(E,256)+2E+2W4(E,256)+W4(256,E)]`（路由、BF16 门和共享半片），PLE 两投影 `W8(E,H)+W8(E,E)` 及 `800V`。轨迹中三卡均发带共享块的 GU/down；此处计 rank 2 的占位块，不等于它参与共享求和。PLE 只按索引查表，不扫描整份第二分片。

**专家去重。** 每专家 `2W4(E,512)+W4(512,E)=1597440 B`，含尾部的驻留槽 `1597696 B`，含草稿共 `41b` 槽/卡。令 `U[r,l]` 为第 l 层四行 Top-8 在 rank r 的不同专家数，表中另加 `1597440 × Σ_l U[r,l] B`。每层单卡 `0..32`，三卡合计 `8..32`，40 层三卡合计另加 `511180800..2044723200 B`。只有假设四行独立且均匀选取时，期望才是 `b×[1−(248/256)^4]`，对应各卡含路由约 `1.3782/1.3729/1.4173 GB`。本节旧轨迹没有逐层 ID；五轴版实测见 [§5.77](#tp3-route-calibration)。去重复用权重，不省每个有效槽的 `6E×512=6291456 op`；三卡共 R4 `40×4×8=1280` 槽，Prefill 每请求 `40×2015×8=644800` 槽。

**算术与草稿。** 以逻辑输出计，单行主投影 MAC 数 `M=30E(4c+2v)+10E(3q+512k+640)+80H(260+256)+40(E×257+3E×256)+E(H+E)`。R4 表值为 `8(M+512H+EV)`。Prefill 存储支每行 `S=4×4096E+H(260+256)+E(128+512k)` MAC，EH 投影共用一份权重、计算四行。表中 Prefill 为 `2P(M+S)`，rank 2 再扣 `2P×40(3E×256+E)`，双请求为两份。另有每行 GDN 状态更新约 `8×30v×128² op`，密集注意力约 `4×10q×Σ行有效上下文长度 op`；不外推到稀疏长上下文。等效 op 不能直接视作同一类型的硬件指令。

每拍另有两行草稿：一次 EH、三套 GR、草稿 QSA 与共享投影按 U8、路由专家按 U4（共 16 槽）、头按 `800D`。将上述 QSA 和共享半片的 `W4` 换为 `W8`，加路由与门、`W8(4096,E)+2G(272)+G(256)+800D`，不含路由专家约 `70393088/68291840/70341888 B`。命中每槽再走一次存储支 `S`，拒绝则恢复快照。§5.55 的 `22/38` 仅对应其 19 拍，不把整份 MTP 文件当每拍流量。

**状态、激活和通信。** `R=4×[30(6c+v×128²)+9H] B`。双槽各读、写、存首行快照一次约 `6R`，每次拒绝另读写约 `2R`。每请求 KV 新增 `11P×1024k B`；两槽各 2018 位置时，主干每个 KV 只取一次约 `2×10×2018×1024k B`。HC 每行 `4H=32768 B`，R4 的 81 套 GR 每完整遍历一次约 10.62 MB。每 rank 的 FP16 归约逻辑发布量：Verify `80×4×4096=1310720 B`，Prefill `80P×4096=660275200 B`，两行草稿 `2×2×4096=16384 B`，各读两份对端载荷；主头和草稿头另发布 `(4+2)×16=96 B` 的候选。未计旗标、自旋和事务开销；计算、访存和通信可能重叠，不能简单加总为物理耗时下界。

复核入口：`.71` 的 `musa_sym_tp3.hpp`（几何、词表）、`imma_repack.hpp` 与 `imma_u4_experts.hpp`（重排布局）、`imma_repack.hip` 的 `n_act` 与 `dgrid`、`qwen4.cpp:308-375,2631-2672`（投影与 `draft_rows`），以及 §5.55 三卡轨迹。

### 5.57 三卡同步 Prefill、双槽全词表对照与 512-token 实测

`.71:/tmp/tp3-metrics.WGDuj7i9/measure.py corrected` 使用诊断修复版 `strata-poly`（MD5 `e47b288871c826057d33880c25cf6aa5`，不同于 §5.55）。六次独立启动均为 `SHARED_BAL/EXP_ROT=0/0`、`--p2p 0`、同一对 2016-token 提示（SHA256 `7a5d21b3baa727805a8c90d99d12d7d6dde044b82c53b1caac8bcea030e638ea`）。各目录保留 `config.json`、`result.json`、`stdout`、`stderr`；均 `rc=0`，每次退出后无 KFD 进程。

**Prefill（`pp`）。** 仅此组开启 `HERD_ROCM_TP3_PP_WALL=1`。每请求在三卡流排空后开始，最后一块三卡流同步完成后停止。6 次均未复用前缀，分块为 `1024+991=2015` 行；末 token 单独求值，不计入下表同步时间。两请求串行预填充；TTFT 从共同起点算，不能相加。

| 双槽轮次 | 槽 0 同步 ms | 槽 1 同步 ms | 两请求合计 ms | TTFT 槽 0 / 槽 1（ms） |
|---|---:|---:|---:|---:|
| 预热，整对剔除 | 1171.631615 | 806.624443 | 1978.256058 | 1221.93 / 2071.66 |
| 计入 1 | 800.675877 | 806.851613 | 1607.527490 | 841.44 / 1693.11 |
| 计入 2 | 804.654676 | 806.268002 | 1610.922678 | 846.25 / 1696.26 |

4 个热请求均值 `804.612542 ms`，比门限慢 `10.082542 ms`。按原工作模型 `635.62 / 804.612542 ≈ 79.00%`，不是旧版主机提交计时。

**双槽归约对照（每槽 32 token）。** `ref` 立即归约（`HERD_ROCM_AR_GR_PREP=0`），`defer` 延迟归约（`=1`）；`dump_ref` 和 `dump_defer` 分别开启同配置导出。四次均接受 `22/38`、捕获成功 6 次，开关导出前后及两种归约之间，各槽 32 个 token 全部相同。导出保留生产快选词，在图外另算 logits，不用导出运行计性能。

`verify_rows.py corrected/dump_ref corrected/dump_defer --off-ref corrected/ref --off-cand corrected/defer --require-bitwise` 按输入前史、槽、位置与快照对齐。`logits-check.json` 覆盖 `2` 行初始求值、`19×4=76` 行双槽 Verify、`2` 行收尾（每槽共 40 行），每行 `248320` 词。全部 `80` 行及每槽各自的 `38` 行 R4 均为 `KL(立即‖延迟)` 均值和最大值 `0`、top-1 一致率 `100%`、逐位差 `0`。这只验证本次同分组输出，不证明内部残差逐位相同，也不覆盖长跑全程或推翻 §5.46 的 `sb2`、`sb2_exp_rot` 跨分组失败。

**关闭导出与同步计时的独立 Decode。** 每段跳过首拍计时，接受数仍覆盖整段。Verify 不含草稿与提交，整拍均值不含末次异步提交等待。单位为 ms。

| 运行 / 每槽长度 | 总拍 / 计时拍 | 接受数 | Verify | 草稿 | 提交 | 整拍 |
|---|---:|---:|---:|---:|---:|---:|
| `ref` / 32 | 19 / 18 | 22/38 | 10.007 | 0.738 | 0.343 | 11.088 |
| `defer` / 32 | 19 / 18 | 22/38 | 10.012 | 0.735 | 0.339 | 11.086 |
| `full` / 512，延迟归约 R4 | 335 / 334 | 341/670 | 11.750 | 0.908 | 0.337 | 12.996 |
| 同次 `full` 的 R2 尾段 | 6 / 5 | 2/6 | 9.572 | 0.559 | 0.178 | 10.310 |

`full` 两槽前 32 个 token 均与 `defer` 一致。长程 R4 比短程慢 `1.738 ms`，比门限多 `2.390 ms`；按固定 `7.488 ms` 作比较，短程 `74.79%`、长程 `63.73%`。这是同一工作模型的对照，未按上下文长度重新证明物理极限。捕获次数（长程 21、短程 6）和接受数随实际执行而变，不再要求旧版 `12` 次捕获或 `17/40`。

`full-results.json` 按每槽首至末 token 的全部 `511` 个间隔计速。槽 0 等待槽 1 预填充的时间保留在内。

| 槽 | TTFT（ms） | 首至末（ms） | tok/s/槽 | 不同 token 数 | 重复三元组占比 |
|---|---:|---:|---:|---:|---:|
| 0 | 1200.14 | 5271.75 | 96.93 | 248 | 11.37% |
| 1 | 2051.55 | 4529.84 | 112.81 | 239 | 5.29% |

两槽最早首 token 至最晚末 token 为 `5381.25 ms`，合计 `1022 / 5.38125 = 189.92 tok/s`；含预填充的请求墙钟 `6581.43 ms`，合计 `1024 / 6.58143 = 155.59 tok/s`。两者都不是单槽速度。离线汇总与对照脚本在本地 `/tmp/tp3-fix.Ldldzu9R/`。

### 5.58 单卡算力、三卡逐行归约与条件上界

`.71:/tmp/tp3-rowbench.ca8cEfEH/`，`gfx1030`、`hipcc -O3`。首测 `bench.log` 每种算术只预热 1 发、计 10 发，卡 0 首项 U8 dot4 仅 `22.72 TOP/s`。`calibrated.log` 反转卡序和算术顺序，每项预热 256 发，取 7 组各 64 发的中位数。每发 `61440 线程 × 8 链 × 512 次`，每条 dot4、FP32 FMA、half2 FMA 分别计 8、2、4 op；每项每卡核对 491520 个输出。三卡分开测，不是并发峰值。

| 卡 | U8 dot4（TOP/s） | FP32（TFLOP/s） | half2（TFLOP/s） |
|---|---:|---:|---:|
| 0 | 51.907 | 13.022 | 25.948 |
| 1 | 51.558 | 12.914 | 25.674 |
| 2 | 52.166 | 13.060 | 25.957 |

**纯 FP16 归约。** 每图 80 次，预热 2 图，取 7 图三卡共同墙钟中位数（ms/图）。每卡每次 R2/R4 载荷 `8192/16384 B`；Host 发布一份、读两份，BAR2 向两对端各写一份、读本地两份。双槽同序重放，保留系统栅栏。每条路径 R2/R4 各图逐位核对 `983040/1966080` 个值，预热和计时共 9 图分别核对 `8847360/17694720` 个值，零错误，超时与超前检测自测通过。

| 运行 | Host 依次等待 | Host 两线程分别等待 | BAR2 互推 |
|---|---:|---:|---:|
| 首测 R4 | 1.46660 | 1.36024 | 2.15359 |
| 交换 Host 顺序及行数顺序后 R4 | 1.47186 | 1.36537 | 2.08358 |
| 同次 R2 | 1.40940 | 1.29762 | 1.55293 |

**如何约束时间。** 对固定工作量 `F`（按指令族）、显存流量 `B`、链路流量 `L`，若各资源速率上限分别为 `C、W、P`，则用时至少为各卡、各族、各链路 `max(F/C, B/W, L/P)`，吞吐至多为有效产出除以该时间。只对已证串行的阶段相加。以 §5.56 的均匀路由为例，若投影全按 U8 dot4 速率折算，PP 每请求最慢为卡 0 的 `5.0383 Top / 51.907 TOP/s ≈ 97.1 ms`；若 R4 权重只读一遍且按 §1 D2D 读写合计速率折算，最慢为卡 2 的 `1.4173 GB / 435.01 GB/s ≈ 3.26 ms`。BAR2 每对端单向按 §1 的 `4.61 GB/s` 折算，PP `660275200 B`、R4 `1310720 B` 分别约 `143.23/0.284 ms`，未计争用，不能套给 Host。以上为条件估算，微测速率不是硬件上限，归约耗时也不是生产下界；双等待少用的 `0.10649 ms` 不直接抵扣 Verify。§2 门限不变。

### 5.59 同步 Prefill：1024 行归约与紧凑专家网格

**尚未稳定达到 794.53 ms。** 沿用 §5.57 的二进制、原始专家分组和提示。每个进程跑三轮双槽，六次均零前缀复用、三卡同步；首整对预热，后四次按请求平均。行上限 `HERD_ROCM_SYM_TP3_PF_MAXROWS` 只控制归约切片，不改外层 `1024+991` 行。CTA 数由 `HERD_ROCM_SYM_TP3_PREFILL_CTAS` 控制；`HERD_ROCM_MOE_PF_COMPACT_GRID=1` 只发射本卡负责的专家网格。

| CTA | 归约行上限 | 紧凑网格 | 四次热均值（ms/请求） |
|---:|---:|:---:|---:|
| 16 | 512 | 关（基线） | 804.612542 |
| 32 | 512 | 关 | 810.567991 |
| 16 | 1024 | 关 | 801.508052 |
| 32 | 1024 | 关 | 807.938623 |
| 16 | 512 | 开 | 804.516630 |
| 16 | 1024 | 开 | 794.520926 |
| 16 | 1024 | 开（独立进程复验） | 802.189880 |
| 8 | 1024 | 开 | 811.105368 |

16 CTA、1024 行、紧凑网格的首轮热请求为 `794.328295、795.091492、793.797783、794.866134 ms`，均值仅比门限快 `0.009074 ms`。复验为 `802.586196、804.080169、800.865733、801.227420 ms`。八次合并 `798.355403 ms`，比基线快 `6.257139 ms`，比门限慢 `3.825403 ms`，按原工作模型为 `79.62%`。保留该组作候选，不据单轮最低均值宣称达标。

各组双槽输出与基线相同，每轮接受 `22/38`。另关计时、开导出，对照该组合与 `corrected/dump_defer`，`80×248320` 个 logits 逐位相同，KL 均值和最大值均为 0，top-1 一致率 100%。仅覆盖每槽 32 token。原始记录：本地 `/tmp/tp3-fix.Ldldzu9R/` 下 `pp_matrix_v1/`、`pp_matrix_confirm/`、`pp_eight/` 和 `pp_matrix_validation.log`。

### 5.60 跨 2048 的双槽轨迹：第 21 拍切换稀疏 QSA

`boundary96/trace/` 使用 §5.57 的 `defer` 配置加 `rocprofv3`，每槽 96 个 token 均与 `corrected/full` 前 96 个一致。接受 `66/123`，MTP 共 62 拍。双槽拍提议两次，单槽拍一次，故 `R4 = offers − beats = 123 − 62 = 61`，另有 1 个 R2 拍。原检查器只认全双槽段而误报，`measure_mixed.py boundary96 --check-only` 离线复核同一轨迹：三张卡各 61 拍均严格执行 `(Attention 归约 → MoE down → MoE 归约) × 40`，每类每卡 2440 次。

第 20 拍两槽起始位置均为 2046，第 21 拍均为 2047；每槽一次验证两行，后一行使所需容量从 2048 跨到 4096。前 20 拍走 dense；第 21–61 拍每卡每拍各执行 20 次 `q4_qsa_score/topk/attend_split/merge`。TopK 已发射不等于已筛掉块：每 4 个位置一块，完整块数 `floor((p+1)/4)` 到 `p=2051` 才超过 512，未满块的尾部仍保留。

以同序节点三卡最晚结束时刻作切点，周期从前一拍输出头结束到本拍输出头结束。QSA 段取十个注意力层各自从上一层 MoE 归约结束到本层 Attention 归约结束的时长之和，含相邻工作与等待。下表为各段拍中位数（ms），过渡拍单列。

| 拍号 | 周期 | 十个 QSA 段合计 |
|---|---:|---:|
| 2–20 | 19.596 | 3.050 |
| 21 | 55.945 | 7.006 |
| 22 | 58.176 | 6.440 |
| 23–61 | 21.016 | 4.603 |

第 23–61 拍，Agent 3 每拍各核累计时间的中位数分别为 split `1.142`、TopK `0.567`、merge `0.146`、score `0.074 ms`。这些核在三卡并行执行，不能跨卡加总。切换后的稳态周期仍比切换前长约 `1.42 ms`，不能只归因于两拍重捕获。插桩改变等待和调度，以上仅定位工作变化，不从 §5.57 非插桩 Verify 增量 `1.738 ms` 直接扣减，也不把整个核耗时当可回收收益。数据见同一本地目录的 `boundary96/trace/replay_kernel_trace.csv`、`beats.csv` 和 `boundary96/stats.txt`。

### 5.61 稀疏 QSA：产品对象逐位对照与单卡图重放

**选择结果、注意力分块和合并输出通过设备逐位对照。** 本节直接调用产品对象，未经过引擎注册和三卡调度，不证明生产命中、整拍净收益或全词表 KL 达标。

**范围与预算。** §5.60 的插桩包络为每稀疏 R4 拍 TopK `0.567 ms`、split 与 merge 分项中位数之和 `1.288 ms`。按十层、每层两槽各两行，共 40 行估算。TopK 每行按一次读取 1024 个分数、写 2051 个 ID 和一个计数计，约 `492160 B/卡`。按 §1 各卡 D2D 实测带宽折算约 `0.00113 ms`，按 `407.75 GB/s` 对照约 `0.00121 ms`（后者不是 RX 6800 实测）。

注意力按满 2051 项估算：K/V 各读一次，共 `40 × 2051 × n_kv × 256 × 2 × 2 B`；分块结果单向 `40 × n_head × 33 × (256+2) × 4 B`，计一次写和一次读。以下不含 Q、索引、最终输出及重复读取，不假定缓存命中。这是逻辑流量折算，不是 DRAM 计数器读数或硬件极限。

| 卡 | 本地 Q/KV 头数 | KV（B） | 分块单向（B） | §1 各卡带宽（ms） | 407.75 GB/s（ms） |
|---|---|---:|---:|---:|---:|
| 0、2 | 6/1 | 84008960 | 8173440 | 0.231 | 0.246 |
| 1 | 4/2 | 168017920 | 5448960 | 0.412 | 0.439 |

若以插桩包络为起点、仅保留最慢卡的上述流量成本，按两种口径分别相差约 `1.44/1.42 ms`。即使这个条件估算全部兑现，也小于 §5.57 的 `11.750 − 9.360 = 2.390 ms` 缺口；不能把插桩差额直接计入未插桩成绩。

**分发。** `features/grouped-moe/src/seams.cpp` 下 `HERD_ROCM_QSA_TOPK`、`HERD_ROCM_QSA_ATTEND` 分别控制两个 HIP 入口。未设或 `0` 不注册，`1` 启用，其余值（含空串）报错终止。发射前不符合条件走上游；发射后检查错误，不重跑。两条路径均使用调用流，沿用一次选择、一次 split、一次 merge，不增加发射、跨层依赖或跨卡通信。

- `rocm_qsa_topk.hip`：仅 `rows=1/2`、步长 1024、容量 2051、512 块各 4 项。设备位置 `at[0]` 或直接位置加行号。四轮 8 位基数筛选，按块号取同分中的前项，升序展开后附 0–3 个尾项。两行起点并非都按 16 B 对齐，按标量写 ID。
- `rocm_qsa_attend.hip`：仅上述两种头布局、`rows=1/2`、维度 256、容量 2051、无环形寻址、FP16 KV、K 地址 16 B 对齐，工作区至少 `rows × n_head × 33 × 258` 个 float。每块 64 项；点积先舍入第 1 维乘积，再依次对第 0、2–7 维做 FMA（从 0 编号）。预取四个 V，仍逐项累加，按块号顺序合并；空块只写最大值和质量，不读其未写累加值。

**产品与复现。** `.71:/home/kunweiz/PolyStrataHerd-rocm`，`ninja -C build/rocm-gfx1030 -j1 strata-poly`，二进制 MD5 `1e351612c85763aa3d8f9707a0caa086`。产品 gfx1030 ELF 均为 wave32、private 与两类 spill 均为 0。按 `VGPR/SGPR/LDS 字节` 列：TopK `23/28/3108`，split 6/1 `38/26/9728`、4/2 `38/26/3584`，merge `12/46/0`。按 `features/grouped-moe/tests/rocm_qsa_parity.hip` 文件头分步编译（`hipcc -std=c++20 -O3 --offload-arch=gfx1030`），链接本次产品 `qwen4.cu.o` 和两个候选 `.hip.o`，独占设备运行 `LD_LIBRARY_PATH=/opt/rocm/lib /tmp/qsa_parity --time`。本次实际程序为 `.71:/tmp/tp3-qsa.bTGOFkOq/parity`；本机 `/tmp/tp3-qsa.bCvMHSND/` 留有 `build.log`、`topk.note`、`attend.note`、`test.log` 和空的 `journal.test`。

**覆盖。** TopK 共 432 次对照 CPU 稳定排序，包含相等分数、正负零、NaN、正负无穷、2048 附近、首次真筛选、尾项、最大位置、同图改变位置和分数，以及直接位置。注意力 44 组对照上游，比较完整工作区和输出位型，含首乘舍入见证、空行、1、63–65、2048–2051 项和保护区。另有 16 组双槽同图复用，保存首槽输出后再核对两槽；检查非目标块数、环形、Q8、工作区少一个 float 时拒绝且不写入。

**单卡热图时间**（µs/次；每图预热一次后用 HIP 事件计 128 次重放的均值，固定末组输入，非独立进程复验）。

| 操作 | 单行上游 | 单行特化 | 双行上游 | 双行特化 |
|---|---:|---:|---:|---:|
| TopK | 39.276 | 9.720 | 39.572 | 9.666 |
| split + merge，6/1 | 59.640 | 30.277 | 63.802 | 37.251 |
| split + merge，4/2 | 47.722 | 23.922 | 51.930 | 24.951 |

### 5.62 三卡稀疏 QSA：首次 96-token 四臂与实际图

**两项同开，Verify 从 12.597 降至 11.883 ms，整拍从 13.844 降至 13.083 ms。** 这是同一版 `1e351612c85763aa3d8f9707a0caa086` 的首次短程对照，每臂一个进程、一次双请求，顺序 `00 → 11 → 10 → 01`。两位依次为 `HERD_ROCM_QSA_TOPK` 和 `HERD_ROCM_QSA_ATTEND`。固定原始专家分组、延迟归约、P2P 关、16 CTA、1024 行上限和紧凑网格；仅取引擎 `bgen_step MTP` 计时，不开 `rocprofv3`、logits 导出或 PP 同步计时。

四臂两槽各 2016 个提示 token，复用为 0；每槽全部 96 个输出 ID 均等于 `corrected/full` 同槽前 96 个。各臂 `rc=0`、`capture-ok=21`、接受 `66/123`，62 拍中 61 拍双槽、1 拍单槽。下表均为 ms；最后一列是从两请求发出到两槽结束的墙钟，包含两次预填充。

| 开关 | Verify | 相对 00 的 Verify 差 | Draft | Commit | 整拍 | 双请求墙钟 |
|:---:|---:|---:|---:|---:|---:|---:|
| 00 | 12.597 | 0.000 | 0.905 | 0.342 | 13.844 | 2959.82 |
| 10 | 12.367 | −0.230 | 0.875 | 0.336 | 13.579 | 2896.31 |
| 01 | 12.302 | −0.295 | 0.865 | 0.326 | 13.493 | 2902.86 |
| 11 | 11.883 | −0.714 | 0.849 | 0.351 | 13.083 | 2941.25 |

**首槽的首末 token 间隔包含第二个请求的预填充。** 四份 `stdout` 均先报槽 0 首个 `T` 和 `BADM 0 1`，再报第二个请求的 `PP`、槽 1 首个 `T` 和 `BADM 1 1`，之后才有 `BT`。以 `11` 为例，首 token 分别在 `1228.54/2068.86 ms` 到达，相差 `840.32 ms`；这段时间已计入槽 0 的 `1712.68 ms`，槽 1 的 `822.55 ms` 不含它。按各自 95 个间隔算得 `55.47/115.49 tok/s`，不能据此判断两槽的纯解码速度，也不能用本轮最短墙钟判定哪个 Verify 最快。

**另开插桩核查 `11`。** 三卡各 61 个完整 R4 均为 `(Attention 归约 → MoE down → MoE 归约) × 40`，每种标记每卡 2440 次。按发射顺序，每卡第 21–61 拍的稀疏主干有 `41 × 10 × 2 = 820` 组 `score → TopK → split → merge`；加草稿 `41 + 40` 组、单槽 R2 的 10 组、末行非图执行的 10 组，共 921 组。每卡特化 TopK 命中 911 次，特化 split 与 merge 各 921 次。末行 10 次上游 TopK 是预期回退：`qwen4.cpp:2126–2137` 在无设备位置指针时按实际长度而非 4096 容量桶给出分数步长，未满足 1024；对应 score 网格 X 为 16896 而非 32768。

下表为每卡 **全部 41 个稀疏 R4 拍**（含 21、22 拍）的插桩中位数，单位 ms/拍。每拍先累计各核耗时，四核合计也逐拍求和后再取中位数。旧图为 §5.60 的 `e47b`，除二进制和两项 QSA 开关外还未设 1024 行上限和紧凑网格；它不是本节同版 `00` 性能对照。

| 轨迹 | Agent | score | TopK | split | merge | 四核合计 |
|---|---:|---:|---:|---:|---:|---:|
| 旧 | 1 | 0.069 | 0.550 | 1.105 | 0.143 | 1.870 |
| 11 | 1 | 0.069 | 0.096 | 0.484 | 0.127 | 0.776 |
| 旧 | 2 | 0.071 | 0.557 | 0.802 | 0.145 | 1.575 |
| 11 | 2 | 0.071 | 0.102 | 0.314 | 0.128 | 0.616 |
| 旧 | 3 | 0.074 | 0.567 | 1.142 | 0.146 | 1.931 |
| 11 | 3 | 0.074 | 0.099 | 0.494 | 0.128 | 0.794 |

三卡并行，表内核耗时不能跨卡相加，也不能抵扣未插桩整拍。本次新图命中证据只来自 `11`，不外推到 `10`、`01`。复算目录 `/tmp/tp3-fix.Ldldzu9R/`：`qsa96/{00,10,01,11}/` 各含配置、标准输出、错误日志和结果，`python3 -B qsa_results.py 96` 对照前缀及工作量；`python3 -B check_qsa_trace.py boundary96/trace --arm 00` 与 `python3 -B check_qsa_trace.py trace_11 --arm 11` 核对两份 CSV。

### 5.63 稀疏 QSA：96-token 全词表对照与 512-token ABBA

**保留两项特化作为后续对照，尚未达到冻结工作模型的 80%。** 沿用 §5.62 的二进制、提示和配置，A=`00`，B=`11`。完整双槽 R4 的 Verify 均值 `11.7105 → 10.6105 ms`（少 `1.1000 ms`，降 `9.39%`），整拍均值 `12.9480 → 11.7445 ms`（少 `1.2035 ms`）。按 `7.488 ms / R4 Verify 均值` 算，效率从 `63.94%` 升到 `70.57%`，仍须削减 `1.2505 ms` 才到 `9.360 ms`。两槽都超过 100 tok/s 不等于达到此门限。本轮未开同步 PP 计时，不据 TTFT 更新 §5.59 的预填充结论。

| 顺序 | TTFT 槽 0 / 1 (ms) | 槽 0 / 1 (tok/s) | R4 Verify / 整拍 (ms) | R2 Verify / 整拍 (ms) | 双请求墙钟 (ms) |
|:---|---:|---:|---:|---:|---:|
| A1 | 1178.60 / 2023.98 | 97.50 / 113.56 | 11.708 / 12.924 | 9.558 / 10.300 | 6523.78 |
| B1 | 1198.43 / 2041.55 | 105.56 / 124.63 | 10.604 / 11.738 | 8.961 / 9.649 | 6141.80 |
| B2 | 1175.81 / 2018.58 | 105.33 / 124.39 | 10.617 / 11.751 | 8.959 / 9.640 | 6126.66 |
| A2 | 1168.25 / 2009.74 | 97.25 / 113.05 | 11.713 / 12.972 | 9.541 / 10.292 | 6529.81 |

四次独立进程均 `rc=0`、捕获成功 21 次，每槽 512 个 ID 与修复归约后的 `corrected/full` 同槽全等。每槽用全部 511 个间隔，即 `511000 / gen_ms`，槽 0 仍包含第二请求的预填充。每次 R4 共 335 拍，接受 `341/670`（50.90%）；单槽 R2 尾段 6 拍，接受 `2/6`（33.33%）。引擎分段计时各不计首拍，分别实计 334 和 5 拍；接受计数、双请求墙钟及分槽速率没有剔除首拍。各槽唯一 ID 数为 `248/239`，重复三元组比例为 `11.37%/5.29%`，四臂未变。

**逐位结论限于另测的 96-token 四臂。** 以同版 `00` 为参照，`10`、`01`、`11` 分别与其比较。每组都先核对导出与不导出的 token、接受计数及运行参数，再按字节偏移、序列、位置、输入 ID、快照槽和行号回放；四份输出均与上述修复版前 96 个 ID 一致。每份含 2 个提示末行、244 个 R4 行（两槽各 122 行，其中位置 ≥2048 各 81 行）、槽 0 的 2 个 R2 行和 1 个末行，共 `249 × 248320` 个有限 FP32 logits。三组均 `KL(00‖候选)` 均值及最大值为 0、top-1 一致率 100%、位差 0。512-token 只核对完整 token 流和工作量，没有导出全程 logits，不能把短程 KL 外推到全程或原生精度参考。

原始运行目录 `.71:/tmp/tp3-qsa.bTGOFkOq/`，本地复算目录同 §5.62。`short.log` 记录四臂和插桩；导出 `dump_00` 后连接中断，该臂由目录内的完整 `result.json`、退出日志和逐行数据核实，其余三份见 `resume.log`，长程见 `long.log`。二进制 MD5 `1e351612c85763aa3d8f9707a0caa086`，提示对 SHA-256 `7a5d21b3baa727805a8c90d99d12d7d6dde044b82c53b1caac8bcea030e638ea`，四份 `logits.bin` 各 247326720 字节、MD5 均为 `638639df110e846579078d1ed3952134`。`qsa_arms.py` / `measure_mixed.py` MD5 分别为 `6f0ab2cf41b04339754d612e8a6a9db5` / `736e2547724cfaa05713eb1b5a86fe36`。

从仓库根目录离线复算（Bash，KL 需要 NumPy）：

```bash
d=/tmp/tp3-fix.Ldldzu9R
audit=(python3 -B tools/rocm_tp3_audit.py)
for arm in 10 01 11; do
    flags=()
    [[ $arm == 1? ]] && flags+=(HERD_ROCM_QSA_TOPK)
    [[ $arm == ?1 ]] && flags+=(HERD_ROCM_QSA_ATTEND)
    "${audit[@]}" kl "$d/qsa96/dump_00" "$d/qsa96/dump_$arm" \
        --plain "$d/qsa96/00" "$d/qsa96/$arm" --changed "${flags[@]}" --bitwise || exit 1
done
"${audit[@]}" decode "$d/qsa512/"{A1_00,A2_00}
"${audit[@]}" decode "$d/qsa512/"{B1_11,B2_11}
for arm in A1_00 B1_11 B2_11 A2_00; do
    cmp <(jq -cS '.results[0].toks' "$d/corrected/full/result.json") \
        <(jq -cS '.results[0].toks' "$d/qsa512/$arm/result.json") || exit 1
done
```

### 5.64 联合版 U4 Prefill 与 GDN R4：生产对象单卡对拍

**两条链在合成输入上逐位通过。** strata-poly MD5 为 `20c0acdd53ceab40650fa8658f1bb5fc`。`features/grouped-moe/tests/` 的 `rocm_u4_pf_tile64_parity.hip` 与 `rocm_gdn_r4_parity.hip` 链接同版 gfx1030 产品对象，后者还链接上游 kernels 和 qwen4 对象。权重按产品布局生成，并非 GGUF 抽样。下列 HIP event 时间均为同一设备同址权重热图重放，**不能跨 rank 相加或抵扣三卡同步 Prefill、Verify 或整拍**。

相对前版，imma_u4_experts 对象的 361 个共同核在 VGPR、SGPR、固定 LDS、private、两类 spill、wave 宽和最大工作组大小上无漂移。新增核均为 wave32、private 和两类 spill 为 0。按 VGPR / SGPR / LDS 字节列出：Tile64 为 57/27/17408，GDN front 为 36/46/8704、norm 为 17/11/32、state 为 29/30/0、pack 10 头为 51/14/88、12 头为 51/14/96。

**U4。** 分进程切 `HERD_ROCM_U4_PF_TILE64=0/1`。两臂均捕获两个 256 线程节点：按行量化，再投影。投影 CTA 网格从 (N_pad/64, ⌈rows/4⌉) 改为 (N/64, rows/64)，要求权重和 CompactX 码 16 B 对齐、无补列、至少 512 行且为 64 的倍数。按捕获网格验证选路。

- K→N 为 2048→{2048,3072,3840,4608}、{1024,1280,1536}→2048。七种形状各测 1024、960、512（带 smooth）、31 行。前三类共 21 组走新网格；七组 31 行和另四组边界（448 行、513 行、2047 补至 2048 列、K=256）保留旧网格。
- 32 组每臂共 **53,876,992** 个有限 FP32 输出，逐位一致，保护区完好。权重含 00/ff/88 字节和伪随机双半字节；零输入、±127 输入及负输出比例另验偏置抵消与符号。计时含量化和投影，取 5 组各 12 次重放的每次均值之中位数。

按单请求 1024、960 两块各 30 层 GDN、10 层 QSA 加权，每层各计输入投影和 wo，共 160 对节点。GDN 两投影为 2048→3D、D→2048，QSA 为 2048→2W、W→2048。排除 31 行尾块和共享专家；后者的 down 同为 2048 输出列，但 K 仅 256。

| 借用的 rank 形状 | D / W | 原图 (ms) | Tile64 (ms) | 热图差额 (ms) |
|---|---:|---:|---:|---:|
| 0 | 1280 / 1536 | 88.72735 | 52.31238 | 36.41497 |
| 1 | 1280 / 1024 | 82.10935 | 48.58742 | 33.52193 |
| 2 | 1536 / 1536 | 102.51064 | 59.95434 | 42.55630 |

**GDN。** 对拍直接调用 `try_rocm_gdn_r4`，不证明 `HERD_ROCM_GDN_R4_COMPACT=1` 在引擎命中。生产入口要求 TP3、两个不同序列各两行且位置连续、每对仅首行可带快照；启用 split-cols、其他状态格式或不合形状走旧路。两开关均默认关闭，只接受未设、0、1。

令 v=10/12、D=128v，QKV+Z 和 wo 用对称 U4，BA 用 U8（2v 列补至 64）。参考图核对 PQ256、SN8 和双槽 1024 线程状态核；两图实查线性节点数 12→6。候选源码依次为输入量化、front（3+48v 块 × 256 线程）、norm（2v 块 × 128）、state（4v×2 块 × 1024）、pack（4 块 × 32v）和预量化 wo。scratch 不足或错位、卷积错位、状态或快照指针冲突、8 头、U3、smooth 或非对称输入权重的十个反例均在首发前拒绝；更新状态后不得回退重算。

每种头数各通过 2×(4+2+2+1)=18 组双拍：两种槽位绑定，快照掩码 3/1/2/0 下分别枚举所有允许的回滚子集。快照保留首行后的卷积历史和递归状态，活状态写到第二行；首拍后按掩码恢复，再换输入跑第二拍。另各做两步切图对照，在原输出被覆盖前核对 raw，并比较输入 CompactX、QKV、Z、α/β、活状态、快照、门控后 CompactX 和 wo 输出。独立复算码字节和，零行要求 scale 为 0、码全为 128；含 BA 舍入抵消和保护区检查。

| v | front+norm (µs) | out+quant+wo (µs) | 完整链 (µs) | 完整链差额 (µs) |
|---|---:|---:|---:|---:|
| 10 | 38.744 → 18.488 | 23.080 → 19.680 | 60.592 → 36.718 | 23.874 |
| 12 | 38.264 → 20.335 | 23.121 → 19.400 | 61.898 → 38.929 | 22.969 |

每项交换先后顺序取 11 组中位数。前段与完整链每组重放 32 次；后段因参考核原地覆盖，计时外重建 raw，每组仅跑一次。两段不含状态递推，不相加代替完整链。

本地复算：`cd /tmp/tp3-fix.Ldldzu9R && python3 -B joint_pairs.py joint`。joint/bin.md5 标识构建；build.log 中首次 ELF 检查因工作目录找不到 old.note，完成结果见 finish.log。reference.log、compare.log、gdn.log 对应 trials.log 的三段记录。脚本复算的是 U4 输出数和时间权重；逐位判断来自设备测试，不是用日志重建张量。

### 5.65 三卡同步 Prefill：仅切 U4 Tile64，八次热请求全部过线

**单请求热均从 796.643863 降至 762.408119 ms，节省 34.235744 ms。** 按原工作模型 `635.62 / 762.408119 = 83.37%`，高于对照的 79.79%；候选均值距 794.53 ms 门限有 32.121881 ms 余量。这里只判定 Prefill。**两臂都关闭 GDN R4**，不能代替 GDN 开启时的同配置双项验收。

使用 §5.64 同一二进制、原始专家分组、两个 QSA 开关均为 1，`PF_MAXROWS=1024`、`MOE_PF_COMPACT_GRID=1`、16 CTA。此处两位依次指 `HERD_ROCM_U4_PF_TILE64`、`HERD_ROCM_GDN_R4_COMPACT`，非 §5.63 的 QSA 位。四个独立进程按下表顺序运行；每进程三轮双槽，每槽输入 2016 个 ID、零复用，输出 32 个 ID 与修复后参考前缀一致。三卡同步墙钟覆盖 2015 行正文（1024 + 991），不含末 token 单独求值，不是 TTFT。每进程去掉首整对预热，后两对四次请求全计，不挑槽、不挑段。

| 进程 | 第二对，槽 0 / 1 (ms) | 第三对，槽 0 / 1 (ms) | 热均 (ms) |
|---|---:|---:|---:|
| A1 `00` | 792.952081 / 796.465282 | 796.876039 / 795.068747 | 795.340537 |
| B1 `10` | 767.256288 / 764.288705 | 759.653642 / 765.324698 | 764.130833 |
| B2 `10` | 757.798325 / 763.628598 | 758.419120 / 762.895577 | 760.685405 |
| A2 `00` | 795.488532 / 801.022216 | 795.631829 / 799.646176 | 797.947188 |

**生产图命中另查。** 旧图取 `trace_11`（§5.63 的 `1e351612`，QSA 开、U4/GDN 均未设），新图取 `joint/trace_11`（`20c0acdd`，U4 与 GDN 都开）。两图每卡均有 320 个 bulk 标记，即 2 请求 × 2 块 × 40 层 × 2 次归约；不是 `boundary96` 的 640 标记布局。每卡每请求 1024、960 行各 80 次主投影，31 行尾块另 80 次。新图每请求 160 次大块主投影均命中 Tile64，尾块和共享专家保持旧核。下表只累计大块投影自身，不含 §5.64 计入的前置量化。

| rank | 旧图请求 0 / 1 (ms) | 新图请求 0 / 1 (ms) |
|---|---:|---:|
| 0 | 85.735 / 85.760 | 49.401 / 49.417 |
| 1 | 79.897 / 80.007 | 46.088 / 46.152 |
| 2 | 103.827 / 103.385 | 59.815 / 59.854 |

两图该段忙时最长的都是 rank 2。表中是跨版本插桩忙时，不能跨卡相加或当作同版净差。新图每卡 61 个完整 R4 拍，每拍 GDN 30 层均命中六发链，Attention AR、MoE down、MoE AR 各 40 次。另跑无插桩 96-token `00 / 10 / 11`，两槽各 96 个 ID 与 `corrected/full` 前缀一致；Verify 为 11.978 / 11.853 / 11.046 ms，均 66/123、21 次捕获。62 拍含 61 个 R4 和 1 个 R2，计时去首拍；这不是 512-token 的纯 R4 窗口，也不证明全词表一致。

本地复算（只读已有记录）：

```sh
cd /tmp/tp3-fix.Ldldzu9R
python3 -B check_joint.py --arms 00 10 --pp joint/pp_A1_00 joint/pp_B1_10 --pp joint/pp_A2_00 joint/pp_B2_10 --decode joint/short_00 joint/short_10
python3 -B check_joint.py --arms 10 11 --decode joint/short_10 joint/short_11
python3 -B check_joint_trace.py trace_11 --arm 00
python3 -B check_joint_trace.py joint/trace_11 --arm 11
```

### 5.66 三卡双槽 512：仅切 GDN R4，Verify 节省 0.841 ms，仍差 0.443 ms

固定 `20c0acdd53ceab40650fa8658f1bb5fc`、原始专家分组和 QSA `11`。按 §5.65 的 U4/GDN 位序，`10 → 11` 的 R4 Verify 均值为 **10.644 → 9.803 ms**，整拍为 **11.7705 → 10.934 ms**。按原工作模型 `7.488 / 9.803 = 76.38%`，两次候选都未达到 Verify ≤ 9.360 ms。§5.65 同步 Prefill 762.408119 ms 属于 `10`，不是 `11`；`11` 的同步 Prefill 和独立全程 logits 对照见 §5.68。

| 顺序 | R4 Verify / 整拍 (ms) | R2 Verify / 整拍 (ms) | TTFT 槽 0 / 1 (ms) | 首至末 token 槽 0 / 1 (ms) | 槽 0 / 1 (tok/s) |
|---|---:|---:|---:|---:|---:|
| A1 `10` | 10.655 / 11.788 | 8.942 / 9.622 | 1134.88 / 1942.13 | 4823.83 / 4115.84 | 105.932 / 124.154 |
| B1 `11` | 9.795 / 10.918 | 8.962 / 9.651 | 1126.66 / 1932.30 | 4535.44 / 3829.63 | 112.668 / 133.433 |
| B2 `11` | 9.811 / 10.950 | 8.953 / 9.625 | 1138.85 / 1943.88 | 4546.54 / 3838.90 | 112.393 / 133.111 |
| A2 `10` | 10.633 / 11.753 | 8.967 / 9.647 | 1152.54 / 1958.96 | 4809.51 / 4103.44 | 106.248 / 124.530 |

每臂 R4 共 335 拍，接受 341/670；单槽 R2 收尾 6 拍，接受 2/6。引擎分段各去首拍，分别计时 334、5 拍；逐槽速率则用全部 511 个间隔。四臂两槽各 512 个 ID 与归约修复后的 `corrected/full` 完全相同，唯一 ID 数 248 / 239，重复三元组占比 11.37% / 5.29%。槽 0 重复率没有改善。

**短程证据。** 96-token `00 → 10 → 11` 两次相邻比较各 249 行 × 248320 词，槽 0 / 1 各 126 / 123 行。包括首次求值 2 行、R4 244 行（位置 <2047、2047–2050、≥2051 各 78、11、155 行）、R2 两行和末行一行。两次均逐位相同，平均及最大 KL 均为 0，top-1 一致率 100%。另取 `joint/trace_11`，三卡各 61 个 R4 拍，每拍 40 组 Attention AR、MoE down、MoE AR，30 层均命中 GDN 六发链。逐卡 GDN 忙时中位数为 1.002205 / 1.003043 / 1.159680 ms；第三卡第 21、22 拍为 2.200598 / 2.160919 ms。插桩忙时不跨卡相加，也不代替上表无插桩计时。

从仓库根目录离线复算（Bash，跨版本只比较 `T` 和 `BT` 输出）：

```bash
audit=$PWD/tools/rocm_tp3_audit.py
cd /tmp/tp3-fix.Ldldzu9R
for d in joint/full_*; do
  python3 -B "$audit" decode "$d"
  cmp <(grep -E '^(BT|T) ' corrected/full/stdout) <(grep -E '^(BT|T) ' "$d/stdout")
done
python3 -B check_joint.py --arms 10 11 --decode joint/full_A1_10 joint/full_B1_11 --decode joint/full_A2_10 joint/full_B2_11
for pair in '00 10' '10 11'; do
  set -- $pair
  python3 -B check_joint.py --arms "$1" "$2" --decode joint/short_$1 joint/short_$2 --dump joint/dump_$1 joint/dump_$2
done
python3 -B check_joint_trace.py joint/trace_11 --arm 11
```

### 5.67 AR 与 GR 准备合发、权重复用：两项独立微测

**合发。** `.71` 从 `20c0acdd` 对应源码另编探针，三卡同时跑合成 R4 数据。对照从生产图保留 FP16 归约和 U8 准备两发，候选合为一发；都不含 down、up。Attention（A）原地归约用不同地址，MoE（M）保留负槽及共享专家分工。两进程逐位检查残差、归一化输出、码流、scale 和含偏置的码和，结束序号分别为 32、3376，无错误标记。计时进程每种模式前两轮只对拍，随后七轮交替先后次序；每次取三卡中最长的设备事件时间，再分别取两臂中位数。日志只留中位数，不能重建逐轮配对差。

| 每图实测 80 组 | 原两发 (ms) | 合发 (ms) | 独立中位数之差 (ms) |
|---|---:|---:|---:|
| 80 A | 2.45208 | 2.23356 | 0.21852 |
| 80 M | 2.81744 | 2.34157 | 0.47587 |
| 40 A、40 M 交替 | 2.68392 | 2.33076 | 0.35316 |

生产仍需 80 次归约，只有 40 A 和第 1–38 层的 38 M 可接准备核（第 0 层隔着 PLE，第 39 层进入输出路径）。按两类加权外推 0.33530 ms，按交替图缩至 78 组外推 0.34433 ms。均未计生产图的到达偏差、提交前三卡完成确认和错误检查，不能直接从 §5.66 的 Verify 扣除。

**权重复用。** 逐卡单独测 78 组，改变权重地址而不改内容，输入及输出各组独立。冷图用 78 份，热图反复用一份；两图输出逐位相同，末组分别扰动 down、up 和输入的检查通过。九轮冷–热–热–冷，每次预热四遍、计十二遍的均值；先算每轮两冷均值减两热均值，再取九个差的中位数。

| GPU | down + up 配对差 (ms / 78 组) | 加无状态准备的配对差 (ms / 78 组) | 两图分别 ≥0.5 ms 的轮数 |
|---|---:|---:|---:|
| 0 | 0.478818 | 0.506338 | 0 / 8 |
| 1 | 0.473063 | 0.506458 | 0 / 7 |
| 2 | 0.488942 | 0.519352 | 0 / 9 |

要净省 0.5 ms，每组需 6.4103 µs。仅两投影均未达到；含准备的图即使能复现全部同址差额，每组也只容许约 81 / 83 / 248 ns 额外开销。这是地址复用敏感性，不是缓存命中率或真实预取收益。两图相互包含，不能相加，也不与上面的合发外推叠加。

原始日志在 `.71:/tmp/tp3-collective.BM2TAAQW`，本地副本如下。独立探针包 `/tmp/tp3-collective-proof.OfzAJ2t7/tp3-collective-20c0acdd.tar.gz`（SHA256 `44eac656a5a1fdd76d5ae88bc44d1c7b9313d871c836a333395612edc43d9a09`）含源码、差分和日志；也可在解包后的 `logs/` 执行以下 Python 命令。

```bash
cd /tmp/tp3-fix.Ldldzu9R/tp3-collective.BM2TAAQW
python3 -B - <<'PY'
import re, statistics
from pathlib import Path
ar = re.findall(r'reference=([\d.]+) candidate=([\d.]+)', Path('timed.log').read_text())
a, m, mix = [float(x)-float(y) for x,y in ar]
print('80 groups; two 78-group estimates:', a, m, mix, (40*a+38*m)/80, 78*mix/80)
for i in range(3):
    text = Path(f'reuse{i}.log').read_text()
    for label in ('pair','stateless_full'):
        rows = re.findall('^'+label+r' round=\d CHHC_ms=(\S+)', text, re.M)
        assert len(rows) == 9
        d = [(c1+c2-h1-h2)/2 for c1,h1,h2,c2 in (map(float,s.split(',')) for s in rows)]
        print(i, label, round(statistics.median(d),6), sum(x >= .5 for x in d))
PY
```

<a id="tp3-20c0acdd"></a>

### 5.68 同配置验收：同步 Prefill、双槽全程 logits 和 R4 工作量

**工况。** `.71` 三张 RX 6800，§5.66 的 `20c0acdd`，固定原始专家分组 `SHARED_BAL/EXP_ROT=0/0`、FP16 逐行归约、`p2p=0`、QSA TopK 和 Attend 均开、Prefill 上限 1024 行、紧凑网格 16 CTA。`11` 表示 U4 Tile64 和 GDN R4 Compact 都开。两槽各 2016 个提示 token，复用 0。同步 Prefill、无插桩 Decode 和 logits 导出分别运行，不用诊断时间替代性能。

**Prefill。** 两进程各三对请求，每个进程去掉首整对（含首次冷启动，分别合计 1878.567282、1877.239055 ms），保留后两整对。每请求从三卡流排空计至三卡同步完成，计 `1024+991=2015` 行；提示末 token 单独求值。两请求串行预填充，不加两槽 TTFT。

| 进程 | 第二对合计 ms | 第三对合计 ms | 四个热请求的均值 ms/请求 |
|---|---:|---:|---:|
| `pp1_11` | 1526.492536 | 1525.469640 | 762.990544 |
| `pp2_11` | 1524.002020 | 1520.691453 | 761.173368 |

四对总时间除以 4 得 **1524.163912 ms/对**，除以 8 得 **762.081956 ms/请求**（约 2644.07 正文行/s）。8 个热请求均在 754.841375–765.850078 ms，均低于 **794.53 ms/请求**。冻结基准仍为 §2.1 的 `635.62 ms`，不是本轮 2015 行的硬件极限。PP 进程每槽只生成 32 个 token，不拿它的短程 Verify 验收 Decode。

**Decode 和精度。** §5.66 两个 `11` 进程各 335 个双槽 R4 拍，分别计 334 拍；等权均值 `(9.795+9.811)/2=9.803 ms`，超过 **9.360 ms**。整拍 10.934 ms 和 6 拍单槽 R2 尾段不进该分母。分槽速率保留每槽全部 511 个间隔，含槽 0 等待槽 1 预填充。`final_witness.json` 的候选计时只列 B1，并非 B1、B2 均值。

另用 `dump512_10 → dump512_11` 只切 `HERD_ROCM_GDN_R4_COMPACT`，与各自普通运行核对完整前史、输出和接受计数。2 行初始求值 + 两槽各 670 行 R4 + 双槽末轮各 1 行无提议 + 槽 1 的 12 行 R2 和 1 行无提议 = **1357 行**。槽 0 先结束。每臂 `1357×248320=336970240` 个有限 FP32 logits；逐位差 0，平均和最大 `KL(10‖11)` 均为 0，top-1 一致率 100%。两文件 SHA256 均为 `7a1a1b258f3998a1442c4fa3327dc4ddab0a078425a15c44910dc67f2b3633d0`。这是同分组下 GDN 的增量对照，不是对原生模型、旧跨分组方案或内部状态的逐位保证。

**从实测位置估算每卡工作量。** 按 512 普通四臂 `BT` 的槽号和每次输出 1 或 2 个 token 重建位置，在两份导出中逐一核对 1340 行 R4 的偏移、序列、位置、快照和行号。从第 21 拍起双槽均走稀疏条件；去首后 **19 拍密集、315 拍稀疏**。另测的 96-token `trace_11` 三卡各 61 个 R4 拍，每拍各 40 组 Attention 归约、MoE down、MoE 归约，81 套 GR、30 层 GDN、10 层 QSA。长程按上述图路径和真实位置算量，不是 512 拍的硬件计数。

下表为 `11` 的 **334 拍均值，十进制 MB/拍**。每核各方向对所列张量切片各计一次，不乘 CTA 的重复读取；KV 和索引池在稀疏段按每查询行计，密集 KV 取每槽并集。不计小向量、地址、旗标、自旋和事务放大。`W` 沿用 §5.56 的填充及元数据口径，若 BA 仅取 24 列、GR down 不读权重和，约少 2.56 MB/卡；工具把此修正单列，不重复扣。

| 工作项 | rank 0 | rank 1 | rank 2 |
|---|---:|---:|---:|
| `W` 非路由专家权重，含共享半片及占位 | 730.437 | 725.153 | 761.976 |
| 状态、首行快照（含卷积和 PLE 历史） | 125.264 | 125.264 | 149.963 |
| GR 残差、归一化、分段码流和中间量 | 58.661 | 58.661 | 58.661 |
| 主干 KV 读写 | 81.582 | 163.164 | 81.582 |
| 其余 QSA：索引、选择、分片和局部投影中间量 | 33.052 | 27.009 | 33.052 |
| `ao`、GDN 中间量、PLE、共享专家、路由和输出头中间量 | 20.237 | 20.237 | 20.219 |
| `A` 上述五行之和，不含 `W` | 318.795 | 394.334 | 343.476 |

- 状态按 §5.56 的 `6R`：两槽分别读、写活状态并存首行快照。拒绝后恢复的 `2R` 属于 Commit。GR 的 81 套中含输出 GR；`ao` 的投影写、归约读写和准备核读另列。若逐 CTA 统计，单是 GR 低维分片读就约 169.890 MB，不能加回已含同张量的 `A`。
- 槽首位置 `p≥2047` 时，两行长度 `n=p+1,p+2`。各行读 `⌊n/4⌋` 个索引块，保留 `z=2048+n%4` 个位置。315 拍的 1260 行共 720029 个完整块、2582374 个保留位置，1251 行确需淘汰。64 格分片中 41264 个非空，316 个空片只计最大值与质量，不计部分向量。十层每稀疏拍 KV 请求 `10×2582374×1024k/315` B，按 §5.56 的 KV 头数 `k` 折 83.948 / 167.895 / 83.948 MB；同槽两行没有实测选择 ID，并集只能界于 `max(z₀,z₁)` 和 `p+2`，不是两行请求之和。
- 令 `S` 为本卡每层四行的有效专家槽数，`U` 为不同专家数。字节总量估计 `B=W+A+1597440Σ层U+20484Σ层S`，各项统一用 B。每槽含 512 和 2048 个 FP32 元素各写读一次及一个权重。三卡每层 `ΣS=32`，`8≤ΣU≤32`。若四行独立均匀选专家，才有 `E[U]=b[1−(248/256)^4]`、`E[S]=32b/256`，按卡得 1.705683 / 1.775938 / 1.769627 GB。除以 §1 各卡 D2D 有效速率得 3.9204 / 4.0877 / 4.0680 ms，仅是敏感性计算，D2D 读写合计不等于只读外存带宽。
- 通信另列：每卡每拍 FP16 归约发布 1310720 B，读对端 2621440 B，主头每卡另发布 64 B，仅 rank 2 读两份共 128 B。含主头每卡至少写 324、读 648 个 4 B 旗字；64 B 步长不等于实际总线字节。主机输入每卡 65600 B，rank 2 返回 32 B。不能用 BAR2 速率代替该 coherent-host 路径，或把三卡时间串行相加。

**为何保留门限却不宣称硬上界？** 即使 1280 个有效槽完全没有跨行复用，本表三卡合计也只有 `5.345113 GB < 3×1.945 GB`。所以按此口径不能断言每卡都必须搬 1.945 GB；不排除单卡热点、重复加载或真实 DRAM 事务达到它。§5.58 的 80 次 Host 顺序微测也短于旧模型的 3.076 ms。本版轨迹没有逐层专家 ID。§5.77 另取五轴路由，未测外存事务与跨卡等待重叠；`7.488 ms` 仍只作冻结比较基准，不把修正量算成提速。

**复算。** 在仓库根执行，Python 3.11+。`tp3-rocm-20c0acdd.tar.gz` 的 SHA256 为 `60c13bdc42dbd6262d2c2d6dfd90d641338b8dfb0c94df5daa1feedf77ebab91`。解包后用 `measure/joint` 可复算计时和工作量；`proof/complete.json` 留有对照结论，`inputs.json` 留原始哈希。包中没有原始 logits 和 CSV，缺失时工具输出 `quality=null`、`trace96_checked=false`，不判为通过。第二条命令需要另备原始文件和 NumPy。

```bash
python3 -B tools/rocm_tp3_workload.py tp3-rocm-20c0acdd/measure/joint
j=/tmp/tp3-fix.Ldldzu9R/joint
python3 -B tools/rocm_tp3_workload.py "$j" --dumps "$j/dump512_10" "$j/dump512_11" --trace "$j/trace_11/replay_kernel_trace.csv"
```

<a id="tp3-frozen"></a>
### 5.69 原始算式复算：为什么门限不等于物理下界

`tools/rocm_tp3_roof.json` 保存 GGUF 分组字节、三卡微测和假设。按历史记录 `0638cc2e` 复算 PP，按 `2be73c86` 复算四行 Verify，不采用早期六行估计。GB、Top 均为十进制，一次乘加按两次运算计。模型不读取引擎延迟作为输入。

```bash
python3 -B tools/rocm_tp3_roof.py
python3 -B tools/rocm_tp3_roof.py tp3-rocm-20c0acdd/measure/joint
```

第二条另按 §5.68 复核 `20c0acdd` 同配置计时。目录若含 `trace_11/replay_kernel_trace.csv`，同时核验 96-token 跟踪中的 PP 投影、归约几何及调用数和 R4 路径；没有 CSV 时 `trace96_checked=false`。两条命令均不重跑设备或重算 KL。

**硬件标定。** 旧 Triad 每个数组 256 MiB，30 轮，两读一写按三倍数组大小计，三卡 `440.89/440.22/441.32 GB/s`，均值 `440.81`，并非权重只读带宽。`hipblasGemmEx` 的 `512×2048×2048` FP16 乘、FP32 累加，预热 20 轮后测 100 轮，三卡 `0.2606/0.2633/0.2611 ms`，即 `16.48/16.31/16.45 TF/s`，均值先取 `16.41`。二者都是独立微测，不是三卡生产核并发吞吐。

**分组。** 取主干 0–39 层，`R=21,390,950,400` 为路由专家；旧式假设等分的 `D=(GDN+QSA+共享专家)/3=509,096,106.667`，假设复制的 `C=GR_hc+Router=446,136,320`，全输出头 `O=417,177,600`，单位均为 B。这里分的是文件编码体积，并非重排后各卡必须从外存读取的字节。

**Prefill 每卡 1024 行。** 三投影的路由专家按槽数计，余项用 `D/1.06` 和 `C` 近似参数个数。混合 F32、BF16 与量化张量并不遵守这个固定字节比，原式也没有完整覆盖 PLE、MTP 等工作。

```text
F = 40×1024×8×(3×2048×512)×2/3 + 2×1024×(D/1.06 + C)
  = (0.687195 + 0.983612 + 0.913687) Top ≈ 2.584494 Top
计算 = F / (16.41×10⁹) = 157.495067 ms     （F 以 op 代入）
通信 = 80×(0.745 + 1.322) = 165.360 ms
独立访存估计 = (R/3 + D + C)/(440.81×10⁶) = 18.342481 ms，不再相加
```

通信两项都是三卡同时访问 coherent host，主机墙钟含提交到三流完成；各预热 10 轮，40 次排序取下标 20。`0.745 ms` 是每卡 `120×256T` 写 4 MiB；`1.322 ms` 是另一探针 `15×256T` 交错读两对端共 8 MiB、加本地并写回，不含发布。拼出的 `2.067 ms` **不是一次完整 AR 实测**；原 `120×256T` 读写合测为 `3.186 ms`。旧式先把计算与通信之和取到 `322.855 ms`，再按 §2.1 外推，未舍入外推值除以 0.8 得门限 `794.53 ms`。只按正文 2015 行外推则为 `635.305493 ms`，仅作敏感性比较。

**四行 Verify。** 假设每行从 256 个专家中均匀选 8 个、行间独立，则每层全局去重期望 `U=256×(1−(248/256)⁴)=30.531005859375`。每卡 `R/3×U/256 + D + C + O/3 = 850,374,000 + D + C + 139,059,200 = 1,944,665,626.667 B`。除以 `440.81×10⁶` 得 `4.4115733 ms`。旧一行和两行 FP16 AR 三卡分别 `20.449/20.449/20.452` 和 `38.372/38.372/38.371 µs`，均值先取 `20.45/38.37`。§2.2 的三种外推分别用 `20.45+3×6`、`20.45+3×(38.37−20.45)`、`2×38.37`。其中每增一行 `6 µs` 是假设，不是四行测量。冻结第一种：`4.4115733+80×38.45/1000 ≈ 7.488 ms`，除以 0.8 为 `9.360 ms`。这没有证明访存与通信完全串行，也没有计全 KV、激活和重读。

**与真实正文对账。** `20c0acdd` 在三卡排空后开表，`1024+991` 行执行完并同步三卡后停表；最后一行另作 eval，不是 TTFT。两进程各三对请求，去掉各自首对，四对热请求合计分别 `1526.492536/1525.469640/1524.002020/1520.691453 ms`，均值 `1524.16391225 ms/对`，即 §5.68 的 `762.081956125 ms/请求`。每卡每请求 80 次归约各分两块，逻辑发布 `80×2015×2048×2=660,275,200 B`，读两对端为其两倍。跟踪中每卡两请求的 bulk 归约为 `160+152+8` 发，每发 16 个 256T 块，不是历史探针网格。

三卡每请求共 `40×8×2015=644,800` 个有效专家槽。每块每层专家 `e` 有 `c_e` 槽，R8 按 `Σceil(c_e/8)` 组载入权重，每桶至多补 7 槽，故总组数在 `80,600..98,520`。每组请求 `3×2048×512/2` B 的 U4 码，合 `126.773..154.959 GB`，不是 DRAM 读数。GU 跳过补位，DOWN 仍计算补位，三卡共 `4.056731..4.357379 Top`。再按 §5.56 非路由投影计数、假设路由按 `85:85:86` 均匀分布且不计补位，各卡为 `5.03830/4.95801/5.05480 Top`。套旧 GEMM 吞吐得 `307.026/302.133/308.032 ms`；套 §5.58 U8 dot4 微测得 `97.063/96.163/96.898 ms`。这仅展示选择算力代理的影响，不能把混合投影当成纯 dot4，也不能与旧通信数相加改写门限。

<a id="tp3-06308c29"></a>
### 5.70 四轴同版对照：双槽 512，R4 Verify 少 366 µs，未过门

.71 产品 MD5 `06308c293a4e4d9c8aa49d68a4885bda`。固定 §5.68 的 11 配置，以下四位依次指 `HERD_ROCM_TP3_` 后的 GR_U8、PAIR_ROOM、ROUTE_TOP8、ROUTE_PLAN。第二位复用图键，不是 §5.71 的双槽合发。

**无插桩长程仅 A1→B1 一对，不是 ABBA。** 两臂均有 335 拍 R4，计 334 拍，接受 341/670。另有 6 拍 R2 尾段，计 5 拍，接受 2/6，不混入下表时间。每槽速率按全部 511 个间隔计。

| 臂 | Verify ms | Draft ms | Commit ms | 整拍 ms | 槽 0 tok/s | 槽 1 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| A1 0000 | 9.803 | 0.794 | 0.337 | 10.935 | 112.6782 | 133.4245 |
| B1 1111 | 9.437 | 0.808 | 0.319 | 10.563 | 115.8919 | 137.9880 |

7.488/9.437 = 79.3473%，9.437−9.360 = 0.077 ms。两臂 1022 行 BT（含行末换行）SHA256 同为 `dd35822ab5855841d01d35c0a57a2030d5d206671e46e938300f2be0c97b6a75`。两槽不同 token 数 248/239，rep3 为 11.37%/5.29%，均未变。输出相同不能代替长程 logits 对照。

**96 token 逐项开启。** 五次普通运行同流，均为 61 拍 R4 加 1 拍 R2，计 61 拍，接受 66/123。混合均值含跨界捕获，不能当作纯 R4 稳态收益。

| 配置 | 混合 Verify ms | 整拍 ms | 三卡捕获总数 |
|---|---:|---:|---:|
| 0000 | 11.141 | 12.303 | 21 |
| 1000 | 10.822 | 12.002 | 21 |
| 1100 | 10.430 | 11.617 | 18 |
| 1110 | 10.297 | 11.465 | 18 |
| 1111 | 10.208 | 11.387 | 18 |

**单因素精度已补齐。** 首次 `dump_1100` 遇 PCIe 数据链路超时，原件隔离，不计入结果。重新准入后独立导出 1100、1110，两次均通过前后健康检查和文件散列核对。上表相邻四组各比较 249×248320 个 FP32 logits，逐位相同，平均及最大 KL 均为 0，top-1 一致率 100%。每臂含两槽各 1 行 eval 和 122 行 R4，另有槽 0 的 2 行 R2 和 1 行尾部。导出进程不参与上表计时。

对照 `trace_0000` 三卡各 61 拍 R4，每拍原路径 40 次 A、40 次 M；每卡捕获键为 [7,171,171,7,171,5,87]。Router、GU、DOWN 各 2440 次，GU、DOWN 仍读 int 槽号。Prefill、Draft、R2 和末行均核过原路径。

**长程拒收与重采。** 12 月 23 日 12:23:42（UTC+8），`cmpbase` 导出 `dump512_0000` 时，根端口 00:02.2 报可纠正 BadTLP。它与此前报超时的 05:00.0 是 rank 1 上行链路的两端；不能据此锁定故障部件。该次引擎正常退出，后置检查仍拒收，未继续测候选。再次复位后，三卡六向显存互访通过，`base3.log`、`all3.log` 记录了以下四个进程各自的前后检查：66 个 AER 文件计数全零，设备就绪后无新增内核告警。它们与 A1、B1 **同版、对应开关配置相同，但系统启动批次不同**。后测只增开同步计时或 logits 导出，不替换 A1、B1 的 Decode 时间。

**同步 Prefill（1111）。** 两个独立进程各跑三对请求，每个进程剔除首整对。每请求 2016 个输入 token，计时覆盖三卡排空后的 1024+991 行正文至三卡同步完成，末行 eval 不在表内。四个热请求对的两次正文时间之和依次为 1526.450107、1528.273142、1526.068462、1522.074843 ms。两个进程各自的每请求均值为 763.68081225 和 762.03582625 ms，均低于 794.53 ms 限值。八个热请求平均 **762.85831925 ms**（正文 2641.38 tok/s），635.62/762.85831925 = 83.3208%。

**完整质量（0000→1111）。** 双槽各 512 token，核对每行位置、快照、候选、接受历史与对应的普通输出。每槽各 1 行 eval、670 行 R4、1 行双槽尾部；槽 0 先结束，槽 1 另有 12 行 R2 和 1 行末尾。共 1357×248320 个 FP32 logits，两臂逐位相同，平均及最大 KL 均为 0，top-1 一致率 100%。两份文件各 1347880960 B，SHA256 均为 `7a1a1b258f3998a1442c4fa3327dc4ddab0a078425a15c44910dc67f2b3633d0`，与 [§5.68 的 11 参照](#tp3-20c0acdd) 相同。该结论只针对同流对照，不表示相对原生浮点模型无损。

**派发而非计时。** 1111 两次独立采集 trace_1111、trace_A1_1111 从首次 Verify 起逐卡派发数均为 57684/57684/57808，逐核签名与几何一致。前者 Agent 3 同流时间戳重叠 255 ns，后者 Agent 1 重叠 1260 ns。每卡至少一份完整原始序列通过严格检查，不拼接时间、不用任一份算性能。每卡捕获键为 [7,171,171,7,5,87]。每卡 61 拍 R4 均有 40 组 Attention 归约、MoE down、MoE 归约：40 次 A 和 38 次 M 用归约与 GR 准备融合核，M0、M39 各保留一次独立归约。Router、GU、DOWN 各 2440 次，Router 走 11，两投影均消费 RocmRouteSlot；R2 和末行保留旧路。

**产品 ELF。** .71 的 revise.log 中，repack、U4、TP3 原有 286、362、322 个实例所审八字段均未变。新 Router 01/10/11 为 61/59/61 VGPR，GU 64，DOWN 有/无共享专家 55/52，融合 A/M 38/37，均无 private 或 spill。先导版 Router 71 VGPR，未运行。重链产品对象的 exact_ar.log 三卡 A、M、交错重放通过，末序号 32；exact_route.log 路由和两投影对拍通过。

<a id="tp3-qsa-pair"></a>
### 5.71 双槽稀疏 QSA：每组 16→7 发，五轴 Decode 单因素对照

.71 分卡独占，测试程序 MD5 `66ae4bbad9f288ec5d999f035d6b8fd7`。每卡两种头形、两种槽序、各 9 例，共 36 例。K/V、环形缓存、索引池、分数、TopK、分片向量及最大值与和、注意力输出、Q8_1、ao 和保护区均逐位通过。两种头形的完整段各 7 轮 ABBA 均快于分开发射；仅比较合发覆盖的阶段，不含共用的索引生成、门控及投影。

| 卡 | 实际 Q/KV 头 | 每层配对节省中位数 µs | MAD µs | 按 10 层 × 315/334 外推 ms/拍 |
|---|---|---:|---:|---:|
| 0 | 6/1 | 49.79835 | 0.59995 | 0.4697 |
| 1 | 4/2 | 30.14455 | 0.20125 | 0.2843 |
| 2 | 6/1 | 54.62000 | 0.64185 | 0.5151 |

三卡并行，不能相加，也不能从 9.437 ms 中直接扣除任一卡的外推值。

**五轴产品对象对拍。** 在四轴后追加 `HERD_ROCM_TP3_QSA_PAIR`（默认关，需同时开启 QSA_TOPK 和 QSA_ATTEND），.71 产品 MD5 `186def836841b00d529ab1c4d2d92de2`，SHA256 `8833261d8c25110efda30de2acd951a4be473134e96a7ea722ec1bd1d7a09553`。相对 `06308c29`，repack、U4、TP3、TopK、attend 共 289+366+324+1+3 = 983 个原有核的八项 ELF 资源字段未变。新增 store、score、TopK、`split<2,2>`、`split<6,1>` 依次使用 3、18、23、38、38 个 VGPR，LDS 为 0、0、3108、3584、9728 B，均为 wave32、最大工作组 256，无 private 或寄存器溢出。

用实际链接到产品的对象重链测试程序：三卡 A、M、A/M 交错归约各重放 4 次，末序号依次为 8、16、32；卡 2 的路由、GU 和 DOWN 四臂对拍 30 例通过。双槽合发在三卡各跑上述 36 例，共 108 例逐位通过，核验 16→7 发。这里只证明测试图上的正确性和资源用量，上表计时来自独立原型，不是五轴产品的整机加速。

**同版短程单因素对照。** `186def83` 固定前四位为 1111，仅切换 `HERD_ROCM_TP3_QSA_PAIR`。两臂每槽各生成 96 个 token，均捕获 18 次，接受 66/123。普通进程共 62 拍（61 个 R4 和 1 个 R2），剔除首拍后计时 61 拍。下表单位为 ms/拍，不含导出或插桩进程。

| 配置 | Draft | 混合 Verify | Commit | 整拍 |
|---|---:|---:|---:|---:|
| 11110（关） | 0.844 | 10.251 | 0.323 | 11.418 |
| 11111（开） | 0.854 | 10.025 | 0.314 | 11.193 |

`prior/short1.out` 和 `prior/guarded.log` 中，两次普通运行和两次独立导出均在告警前通过各自的前后检查并取得 `RECORDED`。两臂同流的 249×248320 个 FP32 logits 与 §5.68 的 11 短程参照逐位一致，平均及最大 KL 均为 0，top-1 一致率 100%。在仓库根将 `RAW_FIVE` 指向含原短程数据的五轴续测目录，可复算两臂的历史与精度：

```bash
python3 -B tools/rocm_tp3_audit.py kl "$RAW_FIVE/dump_11110" "$RAW_FIVE/dump_11111" \
  --plain "$RAW_FIVE/short_11110" "$RAW_FIVE/short_11111" --changed HERD_ROCM_TP3_QSA_PAIR --bitwise
```

**首次实图拒收与重采。** 12 月 23 日 14:04:39（UTC+8），采集关闭合发的 `trace_11110` 时，内核报告 `amdgpu_amdkfd_restore_userptr_worker` 占用 CPU 达到 10000 µs 阈值累计 4 次。计数按函数累计，不能把四次都归于本臂。引擎正常退出，但后置检查拒收了这份实图。现场 66 个 AER 文件的计数均为零，不能据此把告警归因于 PCIe 或合发核。复位后重新核验端口与三卡六向显存互访，保留原十个有效阶段的签认和中止记录，使用相同二进制和配置重采实图。以下实图与 512-token 普通单对同属新启动，不与上次短程拼接计时。

**96-token 产品实图只验证派发。** 61 拍 R4 中前 20 拍走稠密路径，后 41 拍每拍有 10 层双槽稀疏 QSA。每卡合发命中 0→410 组，每组从 16 发减为 7 发，少 3690 发。从首次 Verify 起三卡派发总数分别为 57684/57684/57808 → 53994/53994/54118。每卡每拍仍有 40 次 A 和 40 次 M；累计 2440 次 A、2318 次 M 与 GR 准备融合，M0、M39 各自独立。Prefill、Draft、R2 和末行均未误用合发。

重采的对照三卡均无同流时间戳重叠。合发的两次独立采样逐卡完整派发签名、顺序及几何相同。`trace_11111` 的 Agent 1 有两处重叠，`trace2_11111` 的 Agent 2 有五处。Agent 1 用第二份，Agent 2 用第一份，Agent 3 两份均可，各自至少有一份完整原始序列通过检查。不拼接时间戳，不以插桩数据算性能。

**512-token 普通单对。** `perf4.out` 记录同版先关后开各一次，无插桩、无 logits 导出。两臂每槽各 512 token，逐槽速率按 511 个生成间隔计算。335 个 R4 拍剔除首拍后计 334 拍，按两槽位置复算为 19 拍稠密、315 拍稀疏；这不是全长插桩计数。下表前四个时间均为 ms/R4 拍。

| 配置 | Draft | Verify | Commit | 整拍 | 冻结模型达成率 | 槽 0 tok/s | 槽 1 tok/s | 双请求墙钟 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 11110（关） | 0.803 | 9.481 | 0.321 | 10.605 | 78.98% | 115.26 | 137.20 | 5699.72 |
| 11111（开） | 0.808 | 8.930 | 0.326 | 10.064 | 83.85% | 120.16 | 144.22 | 5506.16 |

Verify 缩短 0.551 ms（5.81%），整拍缩短 0.541 ms（5.10%）。按 7.488/8.930 计算达成率，Verify 比 9.360 ms 限值低 0.430 ms。两臂 R4 均接受 341/670，另有 6 拍单槽 R2（计 5 拍，接受 2/6，Verify 9.027→8.956 ms），不并入 R4。两槽生成序列与正确参照相同，唯一 token 数均为 248/239，三元重复率为 11.37%/5.29%。这不等于全词表逐位相同。可分别复算：

```bash
python3 -B tools/rocm_tp3_audit.py decode "$RAW_FIVE/full_11110"
python3 -B tools/rocm_tp3_audit.py decode "$RAW_FIVE/full_11111"
```

**全长质量与 Prefill 未签收。** 两臂普通计时最晚于 14:42:09.824（UTC+8）完成签认。随后独立的 `qual4` 批次中，`dump512_11110` 于 14:44:22.850 写完结果，前后检查均打印通过，1357 行 logits 与 §5.68 的 11 参照逐位一致。但内核在 14:44:29.098 报 `hrtimer: interrupt took 3933 ns`，早于该臂 `.ok` 落盘（14:44:30.437）。下一臂启动前检查拒绝继续，候选 `dump512_11111` 和两个同步 Prefill 进程均未运行。整批 `qual4` 隔离，不用对照文件代替两臂 KL，也不撤销告警前已独立通过的普通计时。

**离线复算四轴完整版。** `tp3-four-complete-06308c29.tar.gz`（246734 B）包含 §5.70 两次重采后的合格记录、§5.71 原型日志和 §5.72 标定，不含五轴产品。请在空目录解包；`audit.py` 复算时序和派发，检查 KL 散列凭证。另有原始 post 目录及 NumPy 时，将 `RAW_POST` 设为该目录的绝对路径，用 `--external` 重算全词表。`complete=true` 表示证据齐备，`passed=false` 因 9.437 > 9.360，故 `--require-gate` 返回 2。

```bash
echo 'b298a9eac1d8d1c364344212d7b6037519af862a47476952804cbaddcf813e42  tp3-four-complete-06308c29.tar.gz' | sha256sum -c - || exit 1
tar xzf tp3-four-complete-06308c29.tar.gz || exit 1
cd tp3-06308c29
python3 -B audit.py
if [ -n "${RAW_POST:-}" ]; then python3 -B audit.py --external "$RAW_POST"; fi
```

补测后，在仓库根用原始 post 目录逐项核对普通进程与导出进程、重放前史并计算全词表 KL：

```bash
post=/tmp/tp3-fix.Ldldzu9R/post
left=0000
for pair in 1000:GR_U8 1100:PAIR_ROOM 1110:ROUTE_TOP8 1111:ROUTE_PLAN; do
  right=${pair%:*}
  python3 -B tools/rocm_tp3_audit.py kl "$post/dump_$left" "$post/dump_$right" \
    --plain "$post/short_$left" "$post/short_$right" --changed "HERD_ROCM_TP3_${pair#*:}" --bitwise || exit 1
  left=$right
done
```

<a id="tp3-bus"></a>
### 5.72 三卡并发标定：四行归约独立图为 18.3991 µs/次

`features/grouped-moe/tests/rocm_tp3_bus_calibration.hip` 在三卡独占时运行，前后健康检查及七组数据校验通过。每组预热 2 轮、测 7 轮，轮换首发卡。各流排空后主机开表，从提交到三卡末事件全部同步为墙钟；各卡事件只包围本流工作，包含流内等待。输入准备、结果回读校验均在表外。事件和墙钟分别取中位数，不将三卡事件速率相加。GB/s = 有效字节数 / (1000 × µs)，不计事务放大、旗标或只读测试的校验和写回。

| 路径 | 每卡读/写 MiB | 各卡事件读写合计 GB/s（0 / 1 / 2） | 三卡墙钟 µs | 三卡按墙钟读/写 GB/s |
|---|---:|---:|---:|---:|
| 显存只读 | 512 / 0 | 485.799 / 483.681 / 443.987 | 1242.797 | 1295.958 / 0 |
| 显存读写 | 512 / 512 | 414.550 / 414.684 / 389.465 | 2789.373 | 577.410 / 577.410 |
| 主机映射区单写 | 0 / 16 | 6.926 / 6.926 / 8.935 | 2557.697 | 0 / 19.679 |
| 主机映射区单读 | 32 / 0 | 6.828 / 6.700 / 13.038 | 5131.675 | 19.616 / 0 |
| 主机映射区双工 | 32 / 16 | 9.608 / 9.595 / 16.621 | 5423.066 | 18.562 / 9.281 |

**带依赖的实测。** 每卡一张 80 节点、79 边串行图，每节点 4×256T。逐行发布 FP16、等两对端序号后按 (v0+v1)+v2 求 FP32 和；逐次独立地址，检查发布内容、序号、超时和输出位型。每次每卡发布 64 B、读 128 B 的对照为 **1.328933 ms/图**（16.6117 µs/次）；发布 16384 B、读 32768 B 的 R4 为 **1.471931 ms/图**（18.3991 µs/次）。两者只差 0.142998 ms/图，不能据此推断生产图可省这些时间。对照不是输出头，R4 图不含上下游计算与 GR 融合。

**按生产载荷折算，非整机计时。** 上表主机路径为 512×256T 核访问 coherent host 映射区，写本卡、读两对端；双工用独立收发区，不等待对端发布。不是 DMA 拷贝或 BAR2 直访。分别按三卡墙钟等比例缩放：

| 工作量 | 每卡发布/读取 B | 相对 16/32 MiB 的倍数 | 单写 / 单读 / 双工 ms |
|---|---:|---:|---:|
| PP 每请求正文 1024+991 行 | 660275200 / 1320550400 | 80×2015/4096 | 100.659364 / 201.959475 / 213.427304 |
| R4 每拍 80 次归约 | 1310720 / 2621440 | 80/1024 | 0.199820 / 0.400912 / 0.423677 |

PP 实际为两块各 80 次、每发 16 CTA，前后同步范围见 §5.69。单写、单读和双工是不同情景，不把它们相加或叠入已含通信的图时间。按 §5.68 的 334 个计时拍和均匀独立路由假设，三卡逻辑载荷分别为 1.705683 / 1.775938 / 1.769627 GB/拍。除以各卡只读速率得 3.511 / 3.672 / 3.986 ms，改用混合读写速率得 4.115 / 4.283 / 4.544 ms。各情景取最慢卡，不能把三卡时间相加。§5.77 已测得不同的专家复用率，但未测 DRAM 事务与通信重叠。此处保留原假设供对照，不改变 794.53 / 9.360 ms 验收线。

**离线复算。** 在仓库根执行。第二条使用 §5.68 留存包的 measure/joint 补算实际位置上的显存敏感性；不要求重新运行 GPU。

```bash
bus=tools/testdata/rocm_tp3_bus_calibration.txt
python3 -B tools/rocm_tp3_roof.py --bus "$bus"
python3 -B tools/rocm_tp3_roof.py tp3-rocm-20c0acdd/measure/joint --bus "$bus"
```

<a id="tp3-link"></a>
### 5.73 生产协议的物理约束：看根端口，不看端点标称速率

修复后启动的内核 PCIe 日志（`kernel.jsonl` 第 532、564、596 行）中，设备 `04:00.0 / 07:00.0 / 0a:00.0` 分别受 `00:02.0 / 00:02.2 / 00:03.0` 限制，均为 **Gen3**，宽度 `×8 / ×8 / ×16`。内核报告 `63.008 / 63.008 / 126.016 Gb/s`，单位是比特。按 `8 GT/s × 通道数 × 128/130 ÷ 8`，不扣事务开销的单向上限为 `7.876923 / 7.876923 / 15.753846 GB/s`。端点支持 Gen4 ×16 不代表整条路径达到该速率，三个根端口也不保证主机内部无争用。

`pp1_11111` 和 `full_11111` 都记录 `Coherent-Host Direct All-to-All`、`fmt_attn=fp16, fmt_moe=fp16`、`p2p=0`。按规范树 `musa_sym_tp3.hip` 与 `rocm_tp3_gr_u8_rows.cuh`，每层 A、M 两次归约，各卡每行向主机发布 `2048×2 B`，各读另两卡一份，按 `(v0+v1)+v2` 求和。CTA 按行通知，不要求先写完整卡再读；全双工的两向、三卡间取最大用时，不相加。仅对这个协议，忽略旗标、轮询、事务头和其它流量，得到：

| 阶段 | 每卡发布 B | 每卡读 B | ×8 / ×16 线速时间下界 ms | 仅由链路限定的吞吐上限 |
|---|---:|---:|---:|---:|
| 正文 `80×2015` 行 | 660275200 | 1320550400 | 167.648 / 83.824 | 12019.23 正文行/s |
| R4 Verify `80×4` 行 | 1310720 | 2621440 | 0.3328 / 0.1664 | 3004.81 验证拍/s |
| 两行草稿 `2×2` 行 | 16384 | 32768 | 0.00416 / 0.00208 | 不含候选合并与提交 |

§5.56 另计主头与草稿头候选、递归状态和快照。§5.72 同为读写 `2:1` 的大块双工外推正文 **213.427 ms**，含依赖的小包 R4 图实测 **1.471931 ms**，后者比冻结代理 **3.076 ms** 还短。既不能把代理当成必需开销，也不能把独立图当作生产中能全部省掉的时间。只在工作量不可省、各速率确为上限时，§5.58 的 `max(F/C, B/W, L/P)` 才是物理时间下界；只有证明阶段串行才可相加。不同指令族、缓存命中与融合后的中间写读都会改变估算。

#### 换用独立标定，结论对哪些假设敏感？

下表只改变工作量与微测速率的组合，不用生产时间拟合。各行假设所列阶段互不重叠，**不是**生产调度的断言。吞吐用 `2015000 / ms` 或 `1000 / ms`；最后一列才引入 §5.74 的同范围实测时间。两种验证带宽各自延伸到相应的整拍情景，不能将不同模型的成本相加或据此重设验收线。

| 情景 | 合计 ms | 估计吞吐 | 情景时间 / 实测 |
|---|---:|---:|---:|
| PP 投影 + 大块双工 | 520.710 | 3869.72 正文行/s | 68.49% |
| PP 投影 + 分相单写、单读 | 609.902 | 3303.81 正文行/s | 80.22% |
| PP 投影 + 旧两种网格拼接 | 632.674 | 3184.90 正文行/s | 83.22% |
| R4 逻辑量按只读 / 混合速率 + 独立归约 | 5.458 / 6.016 | 183.23 / 166.23 验证拍/s | 60.90% / 67.12% |
| 上一行另计部分草稿、回滚，对照整拍 | 5.797 / 6.380 | 172.51 / 156.75 拍/s | 57.47% / 63.25% |

- **正文。** §5.69 均匀分槽且无补位的投影量逐卡除以 `16.48 / 16.31 / 16.45 TF/s` 取最大，为 `307.283 ms`。三种通信代理分别加 §5.72 的 `213.427304`、`100.659364+201.959475` 或 §5.69 的 `2.067×80×2015/1024` ms。前者没有跨卡等待，第二种不代表整卡先写后读，第三种沿用不同网格。均未完整建模非矩阵工作，也未证明混合指令能达到该 GEMM 速率。
- **四行验证。** §5.72 两种逐卡带宽折算均取最慢卡，再加独立图 `1.471931 ms`。纯带宽模型忽略了小算子的串行开销。另按独立微测估算其中五段：合并归约与 GR 准备、异址 GR down/up、12 头 GDN 热链、稀疏 QSA 合发、路由与两投影，按 `78/80×2.33076 + 1.522665 + 30×0.038929 + 10×315/334×0.0749544 + 路由链` ms 相加。卡 2 合成每层 `U=2 / 10 / 11` 个不同专家时，40 层路由链中位数为 `1.283488 / 2.315239 / 2.437076 ms`，五段合 `6.953 / 7.985 / 8.107 ms`。这些来自 `/tmp/tp3-fix.Ldldzu9R/` 下的 `tp3-collective.BM2TAAQW/{timed,reuse2}.log`、`joint/gdn.log`、`post/{pair2,exact_route}.log`，混用不同构建和冷热条件，未含两次独立归约、剩余 GR、稠密 QSA、QSA 投影、PLE 和输出头等。三行只是合成输入；§5.77 另按逐层实测 U 估计，不能与字节模型重复相加。
- **整拍。** 首拍两槽各接受一次，计时的 334 拍余 339 次接受、329 次拒绝。按 §5.56 草稿两行独立均匀选专家，卡 2 权重 `70.341888 + 1.59744×86×[1−(248/256)²] = 78.793968 MB`。按两种速率折算并加 §5.58 的 `1.40940×2/80 ms` 小行通信，得 `0.212704 / 0.237548 ms`；拒绝回滚按 `2×24.993792×329/334÷389.46487 = 0.126428 ms`。未计命中存储、草稿 KV、候选交换和额外等待；末行只是部分载荷，不是对完整 MTP 的新门限。

**还缺哪项正文标定？** 旧 `ar_4row_probe.hip` 虽有 `16×256T`，但先等齐全卡再用另一核作标量 XOR。§5.77 改用生产对象，实测了 `1024→991` 行的 160 发归约及融合的 GR 准备；尚缺实际专家分布下 R8 的独立计时。不能从生产总时长相减来代替它。

<a id="tp3-final"></a>
### 5.74 修复后同一次启动：五轴正式长测、同步 Prefill 与全词表

**调度范围。** 一次提交两条 `BGEN`，两槽先后预填充；验证阶段把 `[槽0锚点, 槽0候选, 槽1锚点, 槽1候选]` 合批。各槽位置、状态和快照独立。实际日志 `Coherent-Host ... pingpong=1, pf_tiktok=0, p2p=0`：双缓冲交替防止载荷被覆盖，归约仍经主机映射区。规范树 `seams.cpp` 的 `sym_tp3_bgen_step_trio` 与 `rocm_tp3_gr_u8_rows.cuh` 表明每行发布后在同核等待对端。两份 96-token 跟踪中，首个草稿 EH 拼接后每卡的业务核只在一个主流上执行，未见独立的推送、等待核。Prefill 的共享专家副流也不是另一请求。因此本节**不验证**“发布 tik → 先算 tok → 再等 tik”、全 P2P 或完全隐藏通信延迟。

**同一次启动，六个进程。** 使用 §5.71 的 `186def836841b00d529ab1c4d2d92de2`，同一对 2016-token 提示（§5.57），`SHARED_BAL=0, EXP_ROT=0`。固定 §5.68 的联合 11 及 §5.70 的 1111，仅切 `HERD_ROCM_TP3_QSA_PAIR`。`11110 → 11111` 依次各一次普通生成、各一次独立全长导出，再运行两个 `11111` 同步预填充进程；不拼接旧启动测量，不把导出和插桩时间计入性能。不是 ABBA，也没有测本轮开关对 Prefill 的净贡献。

| 五轴 11111 | 冻结参考 ms | 80% 限值 ms | 实测 ms | 参考 / 实测 | 参考 → 实测速率 |
|---|---:|---:|---:|---:|---:|
| 同步正文 Prefill / 请求 | 635.62 | 794.53 | 760.26830225 | **83.6047%** | 3170.13 → 2650.38 正文行/s |
| 双槽 R4 Verify / 拍 | 7.488 | 9.360 | 8.962 | **83.5528%** | 133.55 → 111.58 验证拍/s |

**Prefill。** 同步三卡后开始，到正文 `1024+991=2015` 行全部完成并同步三卡为止；第 2016 行单独 eval，不含在内。两槽串行预填充，每进程三对请求，剔除该进程首整对，余下八次等权平均。表中两种速率均用 2015 行作分子，冻结时间仍按历史 2016 行外推，未调整门限。该均值不是双请求合计，也不是 TTFT。§5.71 的旧启动只有普通计时，不能与本轮质量、Prefill 配对。

| 进程 | 第二对：槽 0 / 1 (ms) | 第三对：槽 0 / 1 (ms) | 热均值 ms/请求 |
|---|---:|---:|---:|
| `pp1_11111` | 757.067966 / 759.723969 | 753.189696 / 759.915435 | 757.4742665 |
| `pp2_11111` | 763.465802 / 762.225739 | 760.669470 / 765.888341 | 763.0623380 |

**Decode。** R4 每槽两行，验证四行不等于产出四个 token。两臂各 335 拍，计时 334 拍，全部 670 个候选中接受 341 个。另有单槽 R2 尾段 6 拍，计时 5 拍，接受 2/6。各段只剔除首拍的分段计时，逐槽计速无剔除。整拍为独立记录的均值，不含末次异步提交等待；分项显示到微秒，舍入后不一定正好相加。

| 配置 | R4 Draft | R4 Verify | R4 Commit | R4 整拍 | R2 Verify / 整拍 | 双请求墙钟 |
|---|---:|---:|---:|---:|---:|---:|
| 11110（关，ms） | 0.824 | 9.481 | 0.334 | 10.638 | 8.969 / 9.650 | 5715.87 |
| 11111（开，ms） | 0.807 | 8.962 | 0.317 | 10.086 | 8.999 / 9.687 | 5479.82 |

合发使 R4 Verify 少 **0.519 ms**（冻结达成率 78.98% → 83.55%），整拍少 **0.552 ms**；R2 未受益。`7.488 ms` 仅针对 Verify，不能拿它除以整拍或用上述百分比表示完整生成吞吐。

| 配置 | TTFT 槽 0 / 1 (ms) | 首至末 槽 0 / 1 (ms) | 槽 0 / 1 (tok/s) |
|---|---:|---:|---:|
| 11110 | 1168.95 / 1980.57 | 4447.55 / 3735.27 | 114.8947 / 136.8040 |
| 11111 | 1121.85 / 1927.73 | 4258.21 / 3552.06 | **120.0035 / 143.8602** |

两臂每槽各生成 512 个 token，按 `511000 / 首至末毫秒数` 计速，槽 0 等待槽 1 预填充的时间也在内。两臂各 1022 条 BT 与参照相同；不同 token 数均为 248 / 239，重复三元组占比均为 11.37255% / 5.29412%（各 510 个三元组）。

**归约与稀疏工作量。** §5.71 的同二进制 96-token 插桩只作派发证据：逐卡 61 个 R4 各有 40 次 A 和 40 次 M，合计 `2440+2318` 次与 GR 准备融合，M0、M39 各 61 次独立，少的 3690 发来自 410 组双槽 QSA，不是省略跨卡归约。此次长程按实际位置复算计时区间为 19 拍稠密、315 拍稀疏。稀疏段共选 2582374 个位置，逐卡每稀疏拍逻辑 KV 读 `83.948 / 167.895 / 83.948 MB`、写 `40960 / 81920 / 40960 B`。这不是实测 DRAM 事务，也不能把 §5.68 旧版的 `W+A` 直接套到五轴融合图。

**增量质量。** 对齐两槽完整前史、位置、快照、接受与拒绝、候选和选中 token。两槽各有 1 行 eval、670 行 R4、1 行双槽收尾；槽 1 另有 12 行 R2 和 1 行末尾。每臂 `1357×248320=336970240` 个有限 FP32 值，原件各 `1347880960 B`，分别与 §5.68 的 11 联合参照逐字比较，SHA256 均为 `7a1a1b258f3998a1442c4fa3327dc4ddab0a078425a15c44910dc67f2b3633d0`。`KL(11110 ‖ 11111)` 平均与最大均为 **0**，top-1 一致率 **100%**。不表示相对原始浮点模型没有量化误差。

**物理结论的边界。** 同工作量下，设最优时间为 `T*`、实测为 `T`，真实吞吐达成率为 `T*/T`。实测给出 `T* ≤ T`。要证明达到真实最优的 80%，还需独立证明正文 `T* ≥ 608.2146418 ms`、R4 Verify `T* ≥ 7.1696 ms`。§5.73 的时间下界小于这两个值，冻结模型又含代理假设。因此能确认两项工程门限都通过，不能据此判定真实最优的 80% 已达到或未达到。

#### 完整 Decode：从第一个槽首词到最后一个槽末词

**实测。** 两槽首次输出相隔 `1927.73−1121.85=805.88 ms`。从最早首词到最晚末词共 `805.88+3552.06=4357.94 ms`，双槽合计 **`1022/4.35794=234.51 tok/s`**。其中 `334×10.086+5×9.687=3417.159 ms` 是两段已计时整拍；扣去这两段与首词差后余 `134.901 ms`，包括两段首拍、无草稿收尾、同步和表外间隙等，未逐项分摊。若从请求开始计入全部预填充和两个首词，则为 `1024/5.47982=186.87 tok/s`。

**工作量。** 按全长导出中两槽逐行选词与草稿比较，335 拍的接拒组合 `00/01/10/11` 各 `86/74/83/92` 拍（1 表示接受，左为槽 0）。两槽各接受 175 / 166 次。双槽 MTP 产出 `335×2+341=1011` 个间隔；双槽无猜收尾再产出 2 个，剩余槽的 6 拍 MTP 产出 `6+2=8` 个，最后无猜再产出 1 个。两个无猜步骤分别验证两行、一行，不付草稿成本。

**条件外推，不是新增验收门。** 固定现有草稿与提交路径，以五轴之前的同词流独立运行校准。命中时补存草稿状态，拒绝时回滚；`ASYNC_COMMIT=1` 下提交余时可能落在下一拍草稿，故只取同臂 `γ = Draft + Commit`。依次使用 `joint/full_{A1_10,B1_11,B2_11,A2_10}` 和 `post/full_{A1_0000,B1_1111}`，每臂的 `(γ4,γ2)` 为 `(1.134,0.680)、(1.122,0.689)、(1.139,0.672)、(1.120,0.680)、(1.131,0.695)、(1.127,0.688)` ms。旧版四种配置与本轮同为 1355 条验证坐标和选词，另有 2 行初始求值。三代产品的 96-token 跟踪按逐卡派发编号核对，从 EH 拼接到草稿头合并的 62 段非运行时拷贝核顺序、签名和几何一致。它支持沿用阶段估计，不证明每拍耗时不变。

保留 `P=635.62`、`V4=7.488` ms。将 §5.69 的 `U(n)=256[1−(248/256)ⁿ]`、GGUF 分组和 `20.45+(n−1)×6 µs/次` 假设外推到 `V2=5.593628`、`V1=4.623940` ms。首拍按其余拍的阶段均值计入，理想化为无额外捕获、末行 eval 或表外开销；实测并未删掉这些开销。

```text
A = 335 × (V4 + γ4) + V2      双槽阶段，直至槽 0 收尾
B = A + 6 × (V2 + γ2) + V1    从第二槽首词到两槽结束
槽 0：P + A    槽 1：B    全部 1022 个间隔：P + B
```

六种外推下，槽 0 为参考的 `82.78%–82.93%`，槽 1 为 `82.53%–82.71%`。合计参考吞吐 `286.00–286.50 tok/s`，实测相当于 **`81.85%–82.00%`**。最快参考来自同一臂 `A2_10`：R4 整拍 `8.608 ms`，`P+B=3567.159 ms`。若另把首槽预填充也计入，理想 `2P+B` 与实测总墙钟之比约为 `76.7%`。这些是给定阶段成本下的估算，**不是硬件上限**。例如在最快参考上单独将 `γ4` 降至 `0.878784 ms` 或将 `V4` 降至 `7.246784 ms`，合计就到 80% 边界。实际逐层专家 ID、外存事务与跨卡重叠不能从派发签名复原。

### 5.75 计时器修复与实机验收范围

`3933 ns` 是三轮处理经过的时间，不是告警阈值。原内核只打印一次警告，但多核挂起计数非零。第二版修复了选定下一事件到设备编程之间的过期窗口，启动时 CPU 11 仍有一次 `4449 ns` 挂起，早于 AMDGPU 加载。第三版保留该修复，在 `kernel/sched/deadline.c` 的 `task_non_contending()` 中，只将 `zerolag_time == 0 && dl_server(dl_se) && dl_se->dl_defer_idle` 新增到原有立即扣减运行带宽分支。空闲服务器补充预算后立即停止时不再排一个零延时 inactive 定时器。未放宽通用三轮退避、计数或告警，也未采用队列补位试验。

| 各约 32.03 秒的独立观测 | 本地 IRQ | 逐 CPU 对账的重试 | 观测到约 950 ms 自重排后又排即时 inactive |
|---|---:|---:|---:|
| 第二版 | 68425 | 217 | 149 / 149 组（142 个 IRQ） |
| 第三版 | 64261 | 52 | 0 / 122 组（117 个 IRQ） |

第三版 426165 条观测记录无丢失。原探针返回 1 的结果保留：CPU 10 同一 IRQ 的两个时基读数被误判为两轮。两份独立的 44 CPU 时基快照给出相同的 REALTIME 偏移 `1798019229644886312 ns`，转换后这一对时间完全相等，余下 52 次与各 CPU 的 `nr_retries` 逐一吻合。另有 14 次正延时 inactive 设定，其中 13 次能与回调配对，不能据剩下一次推断丢失。原版与第三版在 CPU 21 各 384 次到期测试无早发、漏发或重复。证据支持消除了观测到的重复来源，不证明它是历次挂起的唯一原因，也不保证未来不再发生。

**实机。** 第三版 Build ID `33db8ab2fd4a9db6ec96834640f10f6c86466b45`，镜像 SHA256 `3642fb42816c08fe470915aba1ca7b00828630c954072852dbc770eed9d5eab2`。14536 个 ABI 项及 AMDGPU 的 1143 个引用 CRC 一致。一次性引导核实运行镜像后，六向显存互访 144 份载荷通过。正式组 19 个快照覆盖至少 9942447 个事件与 1127 次重试，全部 44 CPU 的 `nr_hangs`、`max_hang_time` 均为 0。至 18:38:32（UTC+8）复核，66 个 AER 文件计数仍为零，软硬件看门狗正常，第三卡初始化锚点后无新增内核告警。

**正常启动与回退。** 实机试启通过后才安装条件默认。无显式一次性选择、管理员仍保留原固定默认、标准内核和 initrd 存在时，先选 `tp3-dma-fixed`；仅在清单自身及 38 项校验通过、无模块覆盖目录时改选 `tp3-zero-33db8ab2`。主配置、内核、initrd 或关键模块变动导致不匹配，或缺少校验模块时，保留标准入口。可手选 `tp3-dma-fixed` 回到同参数标准内核。保留四项入口正文、标准镜像、主 `grub.cfg`、EFI、kdump 与 `grubenv`；原菜单备份在 `.71:/var/backups/tp3-zero-33db8ab2.WyJ4hvPQ/original/`。现场语法与清单、隔离 QEMU 的 27 个选择用例通过。校验需读约 917 MB，未再重启验证实机无人值守选择或其耗时。

### 5.76 正式证据包与规范源码恢复

本机用户目录 `~/.cache/tp3-186def83.gWHpAEjo/` 内的 `tp3-timer-186def83.tar.gz` 为 2393498 B。下列复算核验外部固定摘要、157 项清单、启动身份、计时与质量凭证，结果 `complete=true, passed=true` 指 §5.74 的验收范围。包里有全词表摘要与校验协议、规范增量和复算工具，**没有原始 logits、完整仓库、二进制或模型**。缓存目录可跨重启，应在主动清理缓存前另存。

```bash
set -eu
cd "$HOME/.cache/tp3-186def83.gWHpAEjo"
echo '5a497d6b5ac3f6cd911322ea17403aceee03bbc994cf9aad98d21834c0192557  tp3-timer-186def83.tar.gz' | sha256sum --strict -c -
sha256sum --strict -c SHA256SUMS
TP3_KERNEL_PIN=$(cat THIRD_KERNEL_PIN)
test "$TP3_KERNEL_PIN" = 852c5ea0b3babeabe5af34b33869d1d6e720886a525190b9d11adee30303bf98
export TP3_KERNEL_PIN
d=$(mktemp -d)
tar -xzf tp3-timer-186def83.tar.gz -C "$d"
cd "$d/tp3-timer-186def83"
python3 -B audit.py --require-gate
```

另备正式原件、旧批次和隔离记录时可在该解包目录运行 `python3 -B audit.py --require-gate --external "$RAW" --old "$OLD" --incident "$INCIDENT" --binary "$BIN"`。本次带原件与仅用包内凭证的两份结果逐字相同，SHA256 `2c95db0e69e70ff36a83c6e213cca002b6b22c6ee2de4e7b93dde4161937c071`。

源码恢复用 `bash prior/recover.sh "$ORIGINAL_ROCM_TREE" "$d/overlay"`。输入必须是改动前的规范 ROCm 树，脚本核验基础与上游指纹，只向新目录输出 27 项；将 `overlay/features` 叠到匹配基线的独立完整副本上再构建。本机混合开发树有 19 项相同，`grouped-moe/src/` 下的 `seams.cpp`、`imma_repack`、`imma_u4_experts`、`musa_sym_tp3` 的 HIP/头文件及 `batch-copy-draft/src/seams.cpp` 共 8 项不同。实测分发、R4 图键和错误传播以规范增量为准，不可用混合树或已修改的生产树充当恢复基线。

**单独的内核修复材料。** 同一缓存目录下的 `kernel-33db8ab2/` 有独立 `SHA256SUMS`（清单 SHA256 `e0b79aeb23e0cd0b94be84336c0c7ee08705d9c69d1874286693272ec62d3d46`）、实机时基复算包和启动选择验证包。`hrtimer-rearm.patch`、`server-zero.patch` 依次基于原 `7.0.14-navi21-x99-highbar-dma-limit` 的 `kernel/time/hrtimer.c` 和 `kernel/sched/deadline.c`，不是从通用内核恢复整棵定制树的补丁。已在独立源码副本上用 `patch --fuzz=0 --batch --no-backup-if-mismatch -p1 -N` 无偏移应用，逆序用 `-R` 恢复并与原件逐字比较。

<a id="tp3-route-calibration"></a>
### 5.77 实测路由与独立校准：哪些假设会改变 80% 的结论？

**取得分布，不用诊断时间。** 用原对象重链，对照与 §5.74 的产品逐字相同。只换 `grouped-moe` 的主机 `seams.cpp`，在原分发之后同流另存专家 ID 和排序表，三卡完成后读取。诊断版 SHA256 `56dc5da07beef3d394d772f6c8cb6cc5ef29089d813f9d243ea679f4b991bcba`。相同输入和配置下，两个首词、1022 个 BT 及槽间次序与正式输出一致，335 拍四行的位置、token、快照和选词与全词表导出逐行相同。每个有效位置恰归一张卡，同一行的 8 个专家互异。下文只用这次诊断确定工作量，不代替正式计时和 KL。

#### Prefill：逐卡逐层算量，区分通信与投影

**归约独立实测。** 将五轴的四个原 HIP 对象链接到独立探针，经原公开入口，在三卡上按 `1024+991` 执行。每块依次为 `A, M0, (A, M1..38), A, M39`，即 40 次 A、38 次融合 M、2 次边界 M；每发 `16×256T`，保持逐 CTA 旗标、双缓冲及 FP16 线路。使用合成分片和异址输入，不含主干投影。每轮核对边界结果、终态残差、最后一组 A/M 的归一化、码、尺度与和、保护区与旗位，九轮末序号 1440。轮换首发卡，两轮预热后，七轮从提交到三卡全部同步的墙钟为 `291.738010 / 290.681220 / 290.828909 / 290.955236 / 290.620704 / 292.944837 / 293.111833 ms`，中位 **`F=290.955236 ms`**，中位绝对偏差 `0.334532 ms`。F 包含 156 次 GR 准备，不含随后的 GR 投影；不能再加旧通信估计或 PCIe 线速时间。

**实测桶表。** 对 `2 请求×2 块×40 层×3 卡=480` 张表，按原 ID 独立重建每个桶的前缀和，核对 gather 行号、scatter 槽号及所有本地位置的排列，允许同一桶内部改变次序。令 `c` 为每块每层一个专家的有效槽数，`S=Σc`，`G=Σceil(c/8)`，`H=Σceil(c/4)`。这里 H 是组数，不是 §5.56 的通道数。

| 请求 | 三卡 S | 三卡 G | G / H 合计 | U4 码 GB | 所列逻辑读写 GB | 发出点积 Top |
|---|---|---|---:|---:|---:|
| 0 | 210519 / 228766 / 205515 | 28146 / 30426 / 27578 | 86150 / 165659 | 135.502 | 188.058 | 4.149844 |
| 1 | 211313 / 228333 / 205154 | 28317 / 30372 / 27580 | 86269 / 165737 | 135.689 | 188.286 | 4.151841 |

两请求各 644800 个槽。每张表的 U4 码请求 `B₀=1572864G`；再计 GU、DOWN 的输入重读与中间读写，`B₁=B₀+131072H+262144G+12808S` 字节。GU 跳过补位点积，DOWN 仍做满 8 行，故 `O=2097152(2S+8G)` op。B₁ 含可命中缓存的逻辑读取，未计排序、全部元数据及事务放大。两者都不是实测 DRAM 流量。

**条件模型。** 每请求先计算 `P=F+max_r[C_r+max(R_r,Sᵣ共享)]+ε`，再取两请求均值。共享支在副流，不能直接加到路由链上；也不能把一张卡的最大 C 与另一张卡的最大 R 相加。`ε` 是瓶颈轮换、未覆盖算子、资源竞争、冷热差异及重叠引起的有符号偏差，下表置零，不用生产总时长拟合。

- 主流 C 估计 `179.140 / 176.164 / 188.463 ms`。从 §5.56 的非路由投影量扣去 `2×2015×E×(120c+30q)` op 的主 U4 投影和前两卡各 `2×2015×40×(3E×256+E)` op 的共享支（含门；这里 c、q 用 §5.56 定义）。主 U4 按 §5.64 配比，将 `joint/compare.log` 中 `1024、960、31` 行的热重放含前置量化计为 `54.89128 / 51.02362 / 62.78866 ms`。余投影按逐卡 GEMM 折算，状态与密集注意力按 §5.58 的 FP32 FMA 折算。共享支估计 `15.405 / 15.566 / 0 ms`。这些替代速率不证明生产能同速执行。
- R 为本卡 80 张表的独立估算之和。按 §5.72 同卡只读或混合带宽 W、§5.58 同卡 dot4 吞吐 D，分别采用 `max(B₀/W,O/D)` 或 `B₁/W`，统一换成毫秒。**真实路由下的 R8 回放未执行**，不能把情景当作计时或置信区间。

| R8 情景 | P (ms/请求) | 正文行/s | P / 760.26830225 |
|---|---:|---:|---:|
| U4 码与点积取大，只读速率 | 577.119 | 3491.48 | 75.91% |
| U4 码与点积取大，混合速率 | 590.797 | 3410.65 | 77.71% |
| 所列逻辑量，只读速率 | 614.936 | 3276.76 | 80.88% |
| 所列逻辑量，混合速率 | 633.908 | 3178.69 | 83.38% |

#### Decode：专家复用和跨层换卡

去首后的 334 拍共有 `334×40×3=40080` 个单卡记录。按 §5.56，每卡每层不同专家 U 均值为 `5.92328 / 6.01355 / 5.59925`，有效槽数均值为 `10.57283 / 11.45210 / 9.97507`。三卡合计 U 均值 **17.53608**，显著低于独立均匀的 30.53101。各卡每拍路由权重 `378.483 / 384.251 / 357.779 MB`，含 §5.56 非路由项后为 `1.108920 / 1.109404 / 1.119755 GB`，按每个不同专家只读一次计。

整拍先按卡累计后取最大，路由权重均值为 `393.946 MB/拍`；逐层取最大再累计为 `499.358 MB/拍`。13026 对相邻层中有 7054 对的最大 U 卡集合不相交，即使考虑并列，最重的卡也必须轮换。差值 `105.412 MB` 是两种同步假设的差，不是新增读量。

**跨槽调度的代价。** 按原始路由把每个拍层的四行分回两个槽。13360 个拍层中，13335 个有跨槽专家交集。逐卡合批去重共 `79135 / 80341 / 74806` 次，若改为两槽各自去重再相加，则为 `100171 / 106066 / 96066` 次。两槽都独立读取且缓存不复用时，每拍各卡多请求 `100.610 / 123.036 / 101.681 MB` 权重，三卡合计比合批多 `29.03%`。这是**拆开专家投影**的条件代价，不是实测带宽损失，也不能否定保留联合投影、只在其后分槽发布的变种。验证先算后等须同时检查发布、另一槽独立计算、等待的实序及实际暴露的等待时间。

**用独立校准检验敏感性。** `post/route{0,1,2}.log` 中只取 40 个异址、`FAST_PLAN=11` 的四轮中位。对应 `(U, 40 层 ms)` 为卡 0 `(3,1.317524) (8,2.094606) (11,2.442011)`，卡 1 `(3,1.321308) (8,2.081101) (10,2.325412)`，卡 2 `(2,1.274501) (10,2.308832) (11,2.433958)`。按各卡的实际 U 分段线性插值、两端沿邻段外推后除以 40，得到逐层路由链时间。只有 6648 个单卡记录正中锚点，1467 个在区间外。同为 U=8 时有效槽数仍在 8..24，合成路由也没有复现每个实际余数和扇出。

每层分别算 Attention 和 MoE：前者取 GDN 热链或稀疏 QSA 合发，后者取上述路由链。按 §5.73 独立微测，逐卡每层 GDN 为 `36.718 / 36.718 / 38.929 µs`，QSA 为 `74.304 / 66.488 / 74.954 µs`（只计 315 拍稀疏段）。GR down/up 用逐卡异址 `1.507833 / 1.514153 / 1.522665 ms` 除以 78，计到层 2..39 的 Attention 前和全部 40 层的 MoE 前。两种归约代理分别加 `[(40×2.23356+38×2.34157) 或 78×2.33076]/80`，边界再加 `2×1.471931/80` ms。它们已含融合准备或边界通信，不另加 F 或整图小行通信。

| 同步假设 | 线性模型 V4 部分时间 (ms/拍) | 改用较低锚点的敏感性对照 (ms/拍) |
|---|---:|---:|
| 各卡整拍累计后取最大 | 7.406770–7.450235 | 7.048445–7.091910 |
| 逐层求和取最大再累计 | 7.630338–7.673803 | 7.279755–7.323220 |
| 各次归约前分别取最大再累计 | 7.697451–7.740916 | 7.347103–7.390568 |

各拍独立取最大后才跨拍平均。右列在两锚点间用较低锚点，最低以下按 0、最高以上按末锚。真实通信按行通知，不是全卡屏障；表中混有冷热样本，未计密集 QSA、索引、QSA 投影与门控、PLE、其余 GR 和主头，不能把任一项直接当成完整硬件上界。

按 §5.74 同一 `A2_10` 的草稿与提交，1022 间隔的 80% 条件为 `P+335(V4+1.120)+47.859337 ≥ 3486.352 ms`。例如固定 P 为正文 80% 临界 `608.214642 ms`，则 V4 至少要 `7.328591 ms`。按整拍取最大，左列推得 `80.60%–80.94%`，右列为 `77.85%–78.18%`。这是**临界敏感性**，不是用门限当作独立测量。即使固定左列的 `7.406770 ms`，在上表四种独立 P 估计下，完整生成也分别为 `79.89% / 80.20% / 80.76% / 81.19%`。现有证据不能排除判定翻转。

#### 核验材料与中断边界

在本机运行以下命令复算表中情景（Python 3、NumPy，无需 GPU）。`per_beat / per_layer / per_reduction` 对应表中三行，`line / lower_step` 对应两种插值；`fixed_rank` 则先跨拍平均，不与前者混用。

```bash
set -eu
cd "$HOME/.cache/tp3-186def83.gWHpAEjo/sensitivity"
echo 'c7529069c37338b1d8bef910f98b02ca89c10edc748fce319cd0b784cee6c257  SHA256SUMS' | sha256sum --strict -c -
sha256sum --strict -c SHA256SUMS
python3 -IB recompute.py ../route-calibration/tp3-route-calibration.tar.gz
```

在 §5.76 的用户目录下，进入 `route-calibration/`，核对 `tp3-route-calibration.tar.gz` 的 SHA256 `e3e4b35dc3edca564147804579a0f0a3c3408c6510f9b007e434847c8c5e763e`。解到空目录，在解包根运行 `sha256sum --strict -c SHA256SUMS` 和 `python3 -IB verify.py`（需 NumPy）。可重算 480 张 PP 桶表、含首拍的 40200 个 R4 单卡 U/S 和 F 的统计。包内没有词表 ID 或完整坐标，不能用它独立确认选词。`private-raw.2LyMXS8f/` 是另存的**私有**原始资料，不对外分发；按 `ORIGINS` 和 `RECORDS` 核对路径、内容及纳秒时间，保留独立导出文件，不要合并相同内容的两臂。用异机副本重新执行 §5.76 的外部核验，结果与原件逐字一致。

跨槽交集另须原始六份路由文件中的 `r4_0.bin` 至 `r4_2.bin`。先验证 `RECEIPT`（SHA256 `17cfbc22da1116ba831ae240ae251cc3da721ba3b0ea39ec0ec1f2e224be8b10`）及其清单。每卡按小端 int32 读为 `[335,1302]`，去首拍和前 22 列头部后重排为 `[334,40,2,16]`，去除负数；比较逐槽去重数之和与合槽去重数。仅有已脱敏的合槽 U/S 不能反推交集。

路由采集于 19:22:44（UTC+8）正常退出并通过健康检查。20:04:39，系统盘所在 `00:01.0 → 01:00.0` Gen3 ×4 链路报可纠正错误：根端口 Rollover、Timeout，NVMe 端 BadTLP；与三张 GPU 的根端口不同。R8 回放在建远端目录之前即被健康检查拦下，未在目标机编译或运行。只读复查中，SMART 媒介错误、关键警告与 Btrfs 五项设备错误均为 0，44 CPU 挂起计数也保持 0。这不证明链路已恢复。保留此前已经核验的独立样本，不移动告警起点，不在该启动上继续测试。

### 5.78 归约前的长尾与跨槽等待：实图证据和离线对照

**Prefill：同样多的组，不一定同时算完。** 以 §5.77 原始 ID 重建桶长，逐项核对排序表。按请求、块、层、卡对齐同版的两份 96-token 插桩记录（各 480 个坐标）。每卡按 `Dispatch_Id` 找到 A、M 两次归约之间的 GU、局部量化、DOWN，取三核忙时；不同运行只对齐输入和几何，不假设桶内原子排序相同。请求 0 首块（1024 行）、卡 2 无共享支，层号从 0 开始：

| 层 | S / G / H | 最大桶槽数 | 该桶串行轮数 | trace2_11111 (ms) | trace_11110 (ms) |
|---|---|---:|---:|---:|---:|
| 8 | 2125 / 295 / 554 | 783 | 98 | 1.694601 | 1.794398 |
| 9 | 2158 / 295 / 561 | 261 | 33 | 0.944041 | 0.927199 |

原核每个线程块固定一个专家和一段列，按 8 行一轮推进。480 张表中 373 张的最大桶至少 512 槽。允许跨请求，在同卡同块长度下，S、G、H 都严格更小而最大桶更大的 5653 对中，两份轨迹各有 **3483 对**反而更慢（更正初计 3493）；限同请求则为 2806 对中的 1750 / 1734 对。这是分布与时长的关联，不是切片收益。

在 `trace2_11111` 中，每层块先取三卡最长三核忙时再累计，两个请求为 186.680 / 179.304 ms；先按卡累计再取最大仅 151.333 / 150.745 ms。160 个层块均有早卡 M 归约与晚卡 R8 交叠。按各卡三核时间区间的并集与各卡 M 区间并集求交，再逐层块累计，交叠为 106.119 / 94.658 ms，**包含等候**。共享副流忙时的 87.71% 与同卡三核交叠。不能把这些时间直接加到 F，也不能把交叠全算成已隐藏的通信。

按 §5.77 的 G 算两请求平均每卡码量 44.404 / 47.813 / 43.378 GB。假设每组都从显存取码，按项目对照 407.75 GB/s 折 108.90 / 117.26 / 106.38 ms；按 §5.72 各卡实测只读速率折 91.40 / 98.85 / 97.70 ms。拿逐层最长忙时均值 182.992 ms 减两种整卡最大值，差约 66 / 84 ms（§5.74 正文的 8.6% / 11.1%）。这混合了同步假设，未计缓存、其它流量和计算，**不是物理下界或可兑现加速**。

**分片对照。** 从每桶起点每 128 行切一片，保留原 8 行组、尾组和散射位置，单个线程块最多 16 轮。排序核同一次扫描生成独立 600 B 计划，不增发射；实录共 27236 片，各卡单表最多 84 / 79 / 79 片。对 n 行、E 个本卡可归属专家，首片至少用 1 槽，每增一片至少再用 128 槽，故不超过 `E + floor((8n−E)/128)`。E=85/86 时，1024 行上限 148/149，991 行 146/147，不能按实录最大值截断。固定 149 的网格也要付空块开销。本机 gfx1030 单独实例化，原版→分片 GU、量化、DOWN 分别 94→94、16→16、76→74 VGPR，无 private 或 spill；不是目标机生产对象的资源数字。

**Decode 直投对照。** 仅针对联合投影后的 M1..38。按 §5.77 三卡记录保留去首 334 拍的每行 Top8 原位归属，合计 406144 个有效位置；50768 行中仅 3 行全归同一卡。输入只复现归属，投影值和权重仍为合成。对照原主机映射融合单发与两种直接显存四发：立即等待、发布第一槽后先算并发布第二槽再等第一槽。诊断另记首次读旗未齐位、重试数和本卡时钟；零重试不代表传输免费。只有不插桩且三卡全部完成的同工作量墙钟可比较。

从仓库根执行以下离线检查。用 §5.74 规范树的最小源码副本与四份实测对象，不用混合开发树。ROUTES 指已按 §5.77 验签的私有路由目录。含掩码产物也只留本机。

```bash
set -eu
umask 077
t=features/grouped-moe/tests
base="$HOME/.cache/tp3-186def83.gWHpAEjo"
r8="$base/r8-objects.bJP5Ys4r"
(cd "$r8" && echo '52162995f9e6121a94ff1cce29a9e094777ba48a2af34ee4c10d3dc81aa972e3  SHA256SUMS' | sha256sum --strict -c - && sha256sum --strict -c SHA256SUMS)
SRC="$r8/src"
ROUTES="$base/private-raw.2LyMXS8f/tmp/tp3-distribution.uxmCJeqo/live"
d=$(mktemp -d)
mkdir "$d/obj"
c++ -std=c++20 -O2 "$t/rocm_tp3_r8_slice_test.cpp" -o "$d/check"
"$d/check" "$ROUTES"
python3 -B "$t/rocm_tp3_r8_build.py" --src "$SRC" --compile "$d/obj" --objects "$r8/objects"
python3 -B "$t/rocm_tp3_toss_routes_test.py" --routes "$ROUTES"
python3 -B "$t/rocm_tp3_toss_build.py" --src "$SRC" --routes "$ROUTES" --build "$d/toss"
```

**离线链接不等于上卡。** 两项独立探针均已在本机链接。R8 重链使用经原清单逐字核对的四个生产对象，链接产物内六份设备载荷各完整出现一次。直接从对象的设备段取数，生产 GU / 局部量化 / DOWN 为 97 / 16 / 76 VGPR，本机编译的候选为 104 / 16 / 74，均无 private 和 spill。排序核为 10→12 VGPR、2048→2304 B LDS。这里和上文单独实例化的 94 VGPR 是不同编译产物；正式比较前须在同一目标工具链重建候选，不能把编译差异算成切片收益。两项均未接入生产、未上卡，不改变 §5.74 成绩和 §5.77 判定。系统盘链路告警未解除，继续停测。

### 5.79 跨请求 Prefill：先发、算另一请求、再等的五臂对照（离线）

只考察两请求同块、同层的路由专家投影和 M 归约。§5.78 的 `trace2_11111` 中，两请求 M 桶先按卡累计再取最大为 186.886 / 183.857 ms，逐层取最慢再累计为 233.414 / 214.308 ms。二者都含等待，且与 R8 交叠。直投每请求每秩向两卡共发 `2015×40×2048×2×2 = 660275200 B`，按 Gen3 ×8 编码线速折 83.82 ms；M1..38 本地残差读写、归一化输出、量化和共享支等约 8.78 GB，按 407.75 GB/s 折 21.54 ms。两种资源下界不能相加。第一种 M 口径与链路线速相减，约 101.55 ms（§5.74 的 13.36%）只是理想差额；发端写排空、读旗、每请求多 80 次发射等都未扣除。

`--pair` 只用四个实测对象中的生产 R8 五发（排序、输入量化、GU、局部量化、DOWN），不用分片。每请求独立路由、输入、DX 和输出；只在同卡同流按序复用中间工作区。实录三文件对实际解析字节逐一核对长度和 SHA-256。权重和激活是**合成值**，列信号不以 32 为周期；秩 2 的已门控共享支为零，允许本地空行。M0、M39 只改 `fo`；M1..38 按秩顺序合并 FP16 载荷，四通道各自归一化，8192 个值共用单行 scale。每窗另做一次不计时的生产参考；核验逐位置散射、排序、结果逐位相同、行和、保护区与双缓冲旗位。

| 臂 | 载体 | 同卡同流的提交次序（数字为请求） |
|---|---|---|
| 0 | 原生产单写 coherent-host | R8₀ → 融合发等₀ → R8₁ → 融合发等₁ |
| 1 / 3 | 双写 coherent-host / 直接写两卡显存 | R8₀ → 发₀ → 等₀ → R8₁ → 发₁ → 等₁ |
| 2 / 4 | 同上 | R8₀ → 发₀ → R8₁ → 发₁ → 等₀ → 等₁ |

拆发各臂固定 `16×256T`，每片 64 物理行，991 行时末片 31 行。写线程逐一执行系统域 fence，同片同步后发布 READY；反向 ACK 到齐才可复用同一请求的同一 bank。超时、超代或缺片均拒收。1−2、3−4 分别看推迟等待的净节省，1−3、2−4 比较相同时序下的载体。0→1 同时改变写入次数、分片、握手、发射与编译产物，不能当作单因素。

两块各五窗，每窗八层，轮换臂序。每臂每窗两暖、七测、一轮独立诊断。只按同轮 `t=2..8` 将十窗三卡全部完成的 `wall_ms` 相加再除二（`pp_moe`），保留七个配对样本。拆发每臂另有 480 个 `pp_project` 和 15360 个 `pp_probe`：同卡时钟夹住真实投影，检查有效 DX 槽由未写变为有限正值，投影必须位于前一阶段**最后**一片结束与本次发射**最早**一片开始之间。逐片分列 READY₀、READY₁ 和第三代起的复用 ACK，保留首读开销、未齐位、重试数和重试时间。任一 READY₀ 重试即反证该轮从未等候；全命中也只能说该次诊断未见额外轮询。禁止跨卡相减、将 16 片时间相加或用插桩轮计速。

沿用 §5.78 的变量和权限，需 C++20、OpenSSL 开发库、支持 gfx1030 的 HIP 编译器。以下只执行 CPU 程序，不执行 HIP 产物：

```bash
mkdir "$d/paired"
c++ -std=c++20 -O2 -Wall -Wextra -Werror "$t/rocm_tp3_pp_schedule_test.cpp" -o "$d/pp-schedule"
"$d/pp-schedule"
python3 -B "$t/rocm_tp3_pp_inputs_test.py" --routes "$ROUTES"
python3 -B "$t/rocm_tp3_r8_build.py" --paired --src "$SRC" --compile "$d/paired" --objects "$r8/objects"
```

普通编译的 `exchange.o` 只有四个交接核（发/收各含计时和诊断实例）。两种发核均为 22 VGPR、4 B LDS，两种收核均为 87 VGPR、9304 B LDS，均 wave32、无 private 和溢出。ISA 含系统域读旗、缓存失效、写排空、块屏障和计时指令。对照原对象 kernarg 元数据，边界与内部层的序号参数索引分别为 15 和 23。用 §5.77 三卡实录在 CPU 复算诊断轮各表末行：480 行中 8 行合法全零，其余 472 行均能区分只重复前 32 列的错误接收。

设备入口 `replay --pair DIR` 仅接受八项 `HERD_` 配置：前缀 `HERD_ROCM_MOE_PF_` 的 `R8/LOCAL_Q/VEC_SX/COMPACT_GRID/GU_FAST128` 均为 `1`；前缀 `HERD_ROCM_SYM_TP3_` 的 `PF_MAXROWS=1024`、`PF_MOE_AR_GR_NORM=1`、`GR_NORM_QUANT_XN=1`。不另设 CTA 或传输选项。**设备未运行**：系统盘链路故障门仍关闭。离线检查不证明跨卡可见性、隐藏比例或性能；本实验不含共享专家投影、注意力及跨层状态依赖，不能替代整机同步 PP、全长生成和 KL 验收。

### 5.80 ROCm 最终封版核验（2026-12-26）：源码统一、开关裁决与 `.71` / `.50` 实测

#### 构建、二进制哈希与源码一致性

- **上游子模块**：本地 `third_party/upstream` 保持纯净、未修改，锁定在 `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`（`v0.2.20-poly.10`）。（`.71`、`.50` 为非 git 同步副本。）
- **根构建文件校验（SHA-256，三机一致）**：`CMakeLists.txt` `92abf0414bc102caeb13304e3d108b48a9083de428c084e4f27c359556011803`、`cmake/HerdFeatureModule.cmake` `dcfaacd92e846809133fd282320859fcfab274020be32cece29af6011a60b787`、`CMakePresets.json` `8380661b1d330c3ecab2d316dc4c0356ef088d4018529d80858fccd1bd7dc450`。`rsync -azni --delete --exclude='__pycache__/'` 对 `features/` 与 `cmake/` 均返回空输出（零漂移）。
- **清理范围**：原 `scripts/tp3-p2p-patches/` 已合入 `features/grouped-moe/src/musa_sym_tp3.{hpp,hip}` 与 `rocm_tp3_draft_commit_host.hpp` 并删除（3 文件）；删除 25 个已废弃 `rocm_tp3_{toss,pp,r8}_*` / `direct_vram` / `draft_commit_overlay` 文件（9 `toss` + 6 `pp` + 5 `r8` + 5 `direct_vram`/`draft_commit_overlay`）及 `rocm_wave_r19_b2c_int8_ar_test.py`，并将 `rocm_tp3_r8_slice.hpp` 从 `tests/` 迁至 `src/`（`tp3_capacity=149, capacity=318`，保留 `features/grouped-moe/tests/rocm_tp3_r8_slice_test.cpp`）。§5.78/§5.79 中对 `rocm_tp3_toss_*` 的命令仅作历史记录保留。
- **静态与回归测试**：`tools/verify_modules.py` 本地/`.71`/`.50` 均 `21/21 PASS`；`bash tools/delivery_smoke.sh` `REFERENCE_SMOKE_PASS scope=isolated-cpu-baseline-only`（`6/6` CTest）；9 项 Python 契约测试全通过（含修复 `g11` 锚点后的 `musa_wave_x40_gdn_r8_cliff_test.py` `7/7`）。
- **`.71`（3× RX 6800 TP3，`build/rocm-gfx1030/upstream/strata-poly`）**：`md5=d3269ae3ad5b291e6b780d3a483bc2c7`，全量编译警告 `123`（`/tmp/hw71_p24/build_p24_fix.log`），末次增量警告 `1`（`/tmp/hw71_p24/build_p24_final.log`，上游 `runtime.hpp:85`），`16/16` herd 单元 CTest PASS。完整 CMake 构建仅卡在未改动的 `third_party/upstream/engine/src/poly/inkling2_test.cu:2178`（HIP 下 `cudaStreamCaptureModeRelaxed`）。
- **`.50`（1× RX 6800，`build/wip-sage/upstream/strata-poly`）**：`md5=b8892574ff6f480149a320be00e7de74`，编译警告 `117` total / `9` unique（`/tmp/build_50_p24_final.log`），`13/13` 已编 CPU herd CTest PASS。`.50` 实卡 GPU 推理被未触碰的旧进程 PID `526513`（`/tmp/r8_stride1_gpu_parity 0`，持 `/dev/kfd` 与 `/dev/dri/renderD128`，GPU use `0%`，VRAM `2%`）阻塞，本轮仅做只读检查。

#### Phase 2.3/2.4 开关裁决与真 `QKV1` 实测

- **HIP-only 默认 ON（`=0` 精确回滚）**：`HERD_ROCM_MOE_PF_R8_SLICE128=1` 与 `HERD_ROCM_U4_C64_R8_2048=1`（`n_pad_min`: `6144 -> 2048`）。
- **`HERD_GDN_INT8_EF_MP`（默认 OFF，fail-closed）**：已修补 FP32 fallthrough 并复验页错误 `71 -> 71`，非 MTP `BGEN` 可服务；但存在质量与速度代价（`KL=0.027472`, `kl_max=0.078169`, `tvd_mean=0.066755`, `top1=1.0`, `exact_tok=True`，单次 prefill `1799.4` vs `1880.9 tok/s`，仅省 `8.6–10.6 MiB/GPU`），且 Conflict #1 在 TP3 `--batch-mtp` + GDN 快照下 fail-closed 中止（`RC=-6`，`leapquant-v3: HERD_GDN_INT8_EF_MP=1 is incompatible with GDN snapshots`）。
- **`HERD_ROCM_GDN_PF_CHUNK` / `HERD_ROCM_GDN_PF_STRIDED_FUSE`（默认 OFF，fail-closed）**：`leapquant-v3` 单独开启为 `KL=0.0`（`1870.8 / 60.45 tok/s`）；`PF_CHUNK=1` 漂移 `kl_mean=0.127104`（`kl_max=0.897322`, `top1=0.9688`, `1829.6 / 57.85`）；`STRIDED_FUSE=1` 漂移 `kl_mean=0.142779`（`kl_max=0.869452`, `top1=0.9688`, `1679.6 / 58.23`）。
- **BFLA RD（默认 OFF）**：8K 活跃跑测（`bfla_hits=20`, `MIN_KEYS=512`, `TAIL=64`）显示 `RD_COMP=1`（`tau=0.96/0.98`）相对 `RD_COMP=0` 为 `KL=0.0`/吞吐中性，`B_std` prefill 略慢（`2092.25` vs `2104.95 tok/s`）。
- **`HERD_SAW_K6V2`（保持 preflight-only，默认 OFF）**：真 Qwen4 `QKV1` 实测（层 `3, 19, 39`，`pos=0 rows=1024 n_head=16 n_kv=2 dim=256`，`/tmp/eval_k6v2_vs_saw4`）：

| 编解码 | K RMSE / SNR / cos / relL2 / max | V RMSE / SNR / cos / relL2 / max | logit RMSE / max | attn_out RMSE / SNR / cos / relL2 / max |
|---|---|---|---|---|
| `saw4_k4v4` | `0.15942 / 19.31dB / 0.994124 / 0.10825 / 0.8968` | `0.07644 / 19.34dB / 0.994157 / 0.10795 / 0.6823` | `0.19857 / 1.1339` | `0.04037 / 22.82dB / 0.997410 / 0.07226 / 0.5619` |
| `k6v2_raw` | `0.04106 / 31.09dB / 0.999611 / 0.02788 / 1.9374` | `0.28266 / 7.98dB / 0.931086 / 0.39918 / 2.9988` | `0.04984 / 1.4400` | `0.12210 / 13.21dB / 0.978339 / 0.21858 / 2.3202` |
| `k6v2_wht` | `0.04034 / 31.25dB / 0.999625 / 0.02739 / 1.2036` | `0.27911 / 8.09dB / 0.932157 / 0.39417 / 2.5136` | `0.04905 / 1.7466` | `0.12811 / 12.79dB / 0.975711 / 0.22934 / 1.8444` |

`k6v2` 虽提升 K SNR，但 V SNR 塌缩（`19.34 -> 7.98/8.09 dB`）、`attn_out` RMSE 放大约 `3×` 且占用更高（`584` vs `528 B/row`），故不接运行时。

#### `.71` 终版二进制（`d3269ae3`）Phase 3.2/4.1 验收

1. **`B=1..16` 与短中 prefill**（`HERD_MODULES=grouped-moe,batch-copy-draft`, `ENV_18` + `SYM_TP3_P2P=0` + `AR_FMT=fp16` + 5 项 DC 开关, `--layer-split 14,27 --max-context 4096 --batch-mtp --kv-whole --serve`, `128`-tok 提示/`128` new）：

| 配置 | `rc` | `ready_s` | `wall_ms` | `combined_tps` | `decode_combined_tps` | `slot_tps_mean` | Prefill 实测 |
|---|---:|---:|---:|---:|---:|---:|---|
| `b1` | 0 | 77.97 | 1270.56 | 99.956 | 161.181 | 172.498 | 128 tok: `479 ms` (`267.5 tok/s`) |
| `b2` | 0 | 77.28 | 1497.57 | 169.609 | 281.343 | 156.313 | cold `465 ms`, warm `122 ms` (`1052.3 tok/s`) |
| `b4` | 0 | 77.31 | 2322.73 | 218.708 | 344.698 | 92.203 | cold `471 ms`, warm `120–121 ms` |
| `b8` | 0 | 77.53 | 3774.99 | 269.140 | 417.529 | 54.728 | cold `467 ms`, warm `119–121 ms` |
| `b16` | 0 | 77.76 | 5957.92 | 341.059 | 563.858 | 36.040 | cold `465 ms`, warm `119–123 ms` |
| `pf_512` | 0 | 77.18 | 723.24 | — | — | — | 512 tok: `627 ms` (`816.5 tok/s`) |
| `pf_1024` | 0 | 77.24 | 872.19 | — | — | — | 1024 tok: `770 ms` (`1330.5 tok/s`) |
| `pf_2016` | 0 | 77.25 | 1203.07 | — | — | — | 2016 tok: `1107 ms` (`1821.2 tok/s`) |

2. **R8 默认 ON vs `=0` 回滚（`B=2`, `b2_long_2016`, `max_new=64`）**：`exact_tok=true`；`r8off`（`SLICE128=0`, `R8_2048=0`）cold `1161 ms (1737.1 tok/s)` / warm `806 ms (2501.3 tok/s)` / wall `2481.6 ms` / decode combined `249.519`；`r8def`（默认 ON）cold `1084 ms (1859.8 tok/s, +7.06%)` / warm `731 ms (2758.9 tok/s, +10.30%)` / wall `2345.14 ms (-5.50%)` / decode combined `242.248`。

3. **`32K` 4-SOTA 针刺召回**（`HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft`, `saw4k4v`, `HERD_LEAP=1 W=4 R=4`, `--kv q8_0 --max-context 65536 --batch 1 --batch-mtp --lookup 3 --serve`；此组 `max-context=65536`，勿与 `1M` 校准表直接混比）：

| 配置 | `rc` | `ttft_ms` | Prefill 实测 | `dec_tps` | `needle_target[1:32]` | 与 `dense` 一致 |
|---|---:|---:|---|---:|---|---|
| `dense` (`BFLA=0 HACHI=0`) | 0 | 34406.8（冷首跑） | `13125 ms` (`2496.7 tok/s`) | `192.70` | `31/31 exact=True` | `16/16 (31/31)` |
| `cfgC_020_020` (`0.20 / 0.20`) | 0 | 14259.6 | `13488 ms` (`2429.4 tok/s`) | `192.07` | `31/31 exact=True` | `16/16 (31/31)` |
| `bal_033_050` (`0.33 / 0.50`) | 0 | 14149.4 | `13514 ms` (`2424.7 tok/s`) | `192.47` | `31/31 exact=True` | `16/16 (31/31)` |

说明：预填段直接产出首 token（`96454`），`BT 0` 自第 2 token 起流式输出其余 31 个 token，故 `gen_len=31` 且逐位等于 `needle_target[1:32]`。stderr 确认 `leapquant-v3`（`39504 B/head`）与 `turboquant-kv`（`saw4k4v`, `528 B/row`）均激活。

- **健康状态与 AER 说明**：首套 `B=1..16` + `R8_CHECK` 脚本在过渡至 `recall` 时触及 900s 超时，遗留进程经 `SIGTERM`（非 `kill -9`）优雅退出并释放 KFD/VRAM 至 `0%`；独立 `32K` recall 结束后三卡均为 `0%` use / `0%` VRAM / `No KFD PIDs`。`dmesg` 中 `MEMORY_FAULT|GPUVM|amdgpu.*fault` 维持 `56`（最新仍在历史时间戳 `211943.935986`，**0 新增 GPU 缺页**）；综合计数因两条新增 PCIe Data Link Layer **Correctable** AER 从 `70` 增至 `72`（`215851.516194` `0000:05:00.0` `[1002:1478]` `Timeout` 与 `215949.117131` `0000:00:02.2` `[8086:6f06]` `BadDLLP`），无 uncorrectable 错误或复位。

### 5.81 ROCm 终验封版（2026-12-27）：DRY `env.hpp`、三机字节一致、`.71` W1–W3 与 `.50` W1–W3 全量落账

#### 源码一致性、静态卫生与开关默认值核验

- **基准提交与上游**：封版前基线 `9b6947fada3336229462138cd10b0c6ef5921211`；`third_party/upstream` 保持纯净、未修改，锁定在 `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`（`v0.2.20-poly.10`）。`.71`、`.50` 为非 git 同步副本。
- **三机校验和一致**：根构建文件 SHA-256 三机完全一致（`CMakeLists.txt` `92abf0414bc102caeb13304e3d108b48a9083de428c084e4f27c359556011803`、`cmake/HerdFeatureModule.cmake` `dcfaacd92e846809133fd282320859fcfab274020be32cece29af6011a60b787`、`CMakePresets.json` `8380661b1d330c3ecab2d316dc4c0356ef088d4018529d80858fccd1bd7dc450`）；`rsync -rcni --delete --exclude='__pycache__/'` 对 `features/` 与 `cmake/`（含同步后的 `features/batch-copy-draft/tests/qwen4_pod_vision_test.py`，SHA-256 `4d56f48fe5dfe00557b67668f8fbcedc8a00e6df6275bd8ce15b26a890394d17`）在 `.71` 与 `.50` 均返回空输出。
- **DRY 抽离与运行期修复**：
  - 新增 `features/core/include/herd/env.hpp`（`::herd::parse_strict_01_env` / `::herd::parse_strict_01_getenv`，fail-closed 仅接受未设/空/`"0"`/`"1"`），由 `features/grouped-moe/src/musa_sym_tp3.hip` 及 `rocm_wave_r21c_sym_tp3_runtime_test.py` 复用。
  - `features/grouped-moe/src/seams.cpp` 将 `PackedDParityState`/`Guard` 与 `herd_imma_packed_dparity_ptr` 收敛到 `__MUSA_BUILD__`，HIP 下 `g_allow_defer_mulsig` 由 `rocm_defer_mulsig_enabled()` 门控。
  - `features/leapquant-v3/src/seams_qwen4.cpp` 在 `STRATA_USE_HIP` 下启用 `q4_ph128_decide(..., true, 16)`。
  - `features/turboquant-kv/src/{qwen4_hip,seams}.cpp` 将 `saw_record_floats` 行宽扩展到 `kTurbo3V`/`kTurbo4K3V`（`keys > 4096`），放开非 SAW4 模式的 `grouped` BFLA 计划，并在 `preflight()` 增加 fail-closed 护栏 `HERD_ROCM_QSA_FP16_KV=1 requires HERD_TQ_KV=saw4k4v`。
  - `scripts/serve-qwen4-rx6800.sh` 移除过期的 `; --no-graphs` 注释。
- **已测二进制**：
  - `.71`（3× RX 6800 TP3，`build/rocm-gfx1030/upstream/strata-poly`）：`50109848` B，MD5 `b4222978ab6d866ce5b20d03a6d1a8a3`。
  - `.50`（1× RX 6800，`build/wip-sage/upstream/strata-poly`）：`50246136` B，MD5 `6f8c62ed9eca7c9a60f3a4d48bdd2e32`；`build/wip-sage/features/turboquant-kv/herd-sage-logits`：`49483944` B，MD5 `352ca53b1aac31de532335da4c4a7dea`。
- **静态卫生与接线核验**：`python3 tools/verify_modules.py` **`21/21 checks passed`**；`bash tools/delivery_smoke.sh` **`REFERENCE_SMOKE_PASS scope=isolated-cpu-baseline-only`**（`6/6` CTest + `23/23` Python）；`rg -n "google\.com" .`（排除只读 `third_party/upstream/` 与 `.agents/`）仅命中 `AGENTS.md:9` 规范与测试负向断言；`6/6` `features/grouped-moe/src/rocm_*.hip` 均已接入 CMake（`refs=1`），另有 `8` 个 `features/grouped-moe/tests/rocm_*.hip` 为独立 parity/calibration 基准源文件（未注册为 CMake target；其中 4 个见于 `TP3_ROOF_REPORT.md` / `tools/rocm_tp3_roof.py`）。
- **代码实测开关默认极性**：
  - 默认 **ON**（HIP）：`HERD_ROCM_WO_R16_MODE=2`、`HERD_ROCM_MOE_PF_R8_SLICE128=1`、`HERD_ROCM_U4_C64_R8_2048=1`、`HERD_ROCM_GR_PF_FUSE_EPILOGUE=1`、`HERD_ROCM_U8_GR_FUSE_FINISH=1`、`HERD_ROCM_GR_DOWN_EPI64=1`、`HERD_ROCM_GR_FINISH_P1_PAR4=1`、`HERD_ROCM_U8_C64_FW_VEC_LOAD=1`、`HERD_ROCM_U8_FW256_SN8=1`、`HERD_ROCM_MOE_R16_SUBR=4`、`HERD_ROCM_AR_GR_PREP=1`、`HERD_ROCM_WO_PERHEAD128=1`、`HERD_ROCM_GDN_FUSE_CONV_SEQS8=1`、`HERD_ROCM_QSA_TOPK_PAR=1`、`HERD_ROCM_SYM_TP3_GR_NORM_NO_LOCAL=1`、`HERD_ROCM_SYM_TP3_GR_NORM_QUANT_XN=1`，以及 `rocm_tp3_draft_commit_host.hpp:16-19` 的 4 项 Draft+Commit 开关（`HERD_ROCM_TP3_COMMIT_GRAPH`、`HERD_ROCM_TP3_DRAFT_QSA_PAIR`、`HERD_ROCM_TP3_DRAFT_SKIP_DEAD_SHARED`、`HERD_ROCM_TP3_DRAFT_PARALLEL_PROLOGUE`，均经 `resolve_strict_bool_flag` 默认 `true`）。
  - 默认 **OFF**（fail-closed）：`HERD_ROCM_SYM_TP3_P2P`、`HERD_ROCM_TP3_AR_FP32_CAUSAL`、`HERD_ROCM_SYM_TP3_AR_NOFENCE`、`HERD_ROCM_TP3_PF_TIKTOK`、`HERD_ROCM_SYM_TP3_AR_RING_STAGGER`、`HERD_ROCM_SYM_TP3_MOE_PRESUM_FULLCU`、`HERD_ROCM_SYM_TP3_AR_GR_NORM_BATCH4_RMS`、`HERD_ROCM_GDN_PF_NORM_OUT_SYNC_OPT`、`HERD_ROCM_GR_FINISH_64CTA`、`HERD_ROCM_MOE_R16_PER32_H`、`HERD_ROCM_U4_PQ256_PF_META`、`HERD_GDN_INT8_EF_MP`、`HERD_SAW_K6V2`、`HERD_ROCM_GDN_PF_CHUNK`、`HERD_ROCM_GDN_PF_STRIDED_FUSE`、`HERD_BFLA_RD_COMP`（及 `§5.80` 中已证伪/退役的其余实验开关）。

#### `.71` 3× RX 6800 TP3（`b4222978`）Waves 1–3 实测

1. **Wave 1 CTest 与 prompt 实测（`/tmp/accept_71_b422/`）**：
   - `ctest_herd.log`：**`100% tests passed, 0 tests failed out of 154`**（`gpu = 77.32 sec*proc (41 tests)`，总耗时 `94.61 sec`；4 项因 `.71` 无 `.50` `IQ2_M` Qwen4 模型而 Skip：`#169 herd.batch_copy_draft_bgen`、`#170 herd.batch_copy_draft_prefill_over_decode`、`#171 herd.batch_copy_draft_qwen4_pod_vision`、`#172 herd.batch_copy_draft_qwen4_bgen`）。含 `herd.rocm_tp3_draft_commit`（`0.31s`）、`herd.rocm_tp3_r8_slice`（`0.01s`）、`herd.batch_copy_draft_qwen4_pod_vision_self`（`0.05s`）全 PASS。
   - 保留 `.err` 中 `strata serve:` 原始预填行（该目录未保留 Wave 1 JSON 汇总）：`pf_512` `615 ms (832.5 tok/s)`、`pf_1024` `813 ms (1260.1 tok/s)`、`pf_2016` `1097 ms (1838.2 tok/s)`、`b1_128` `519 ms (246.8 tok/s)`、`b2_128` cold `548 ms (233.7)` / warm `119 ms (1074.9)`、`b4_128` cold `495 ms (258.5)` / warm `120–121 ms`、`b8_128` cold `521 ms (245.6)` / warm `120–124 ms`、`b16_128` cold `505 ms (253.3)` / warm `119–123 ms`、`b16_lk3_128` cold `563 ms (227.4)` / warm `119–123 ms`、`b16_lk3_512` cold `504 ms (254.2)` / warm `119–124 ms`、`abba_wo1_a` cold `499 ms (256.5)` / warm `119–122 ms`、`abba_wo2def_a` cold `495 ms (258.8)` / warm `120–122 ms`、`abba_wo2def_b` cold `502 ms (254.8)` / warm `118–125 ms`。

2. **Wave 2 ABBA 与开关裁决（`/tmp/accept_71_w2/summary.json`，16 行全 `rc=0`、`dmesg_d=[0, 0]`、`kfd_post=[]`）**：

| # | 配置 (`arm`) | `batch` / `max_new` | Override (`ov`) | `wall_ms` | `comb_e2e` | `dec_comb` | `steady_dec_comb` | `slot_mean` | `eq` | 备注 |
|---:|---|---:|---|---:|---:|---:|---:|---:|---|---|
| 0 | `b2_b1env_a` | `2 / 512` | `{}` | `5341.3` | `191.714` | `241.039` | `191.739` | `134.538` | `true` | `ver=8.939 draft=0.809 com=0.223 ms`, `341/670 (50.9%)`, `pf=[[1098,1835.8],[722,2791.7]]` |
| 1 | `b2_draft_qsa1` | `2 / 512` | `HERD_ROCM_TP3_DRAFT_QSA_PAIR=1` | `5369.62` | `190.703` | `240.184` | `190.726` | `133.993` | `true` | 该项本就默认 ON（冗余显式 `=1`）；`ver=8.954 draft=0.821 com=0.223 ms` |
| 2 | `b2_wo1` | `2 / 512` | `HERD_ROCM_WO_R16_MODE=1` | `5364.32` | `190.891` | `241.154` | `190.901` | `134.581` | `true` | `ver=8.935 draft=0.806 com=0.216 ms`, `pf=[[1124,1794.3],[721,2796.4]]` |
| 3 | `b2_b1env_b` | `2 / 512` | `{}` | `5333.39` | `191.998` | `240.836` | `192.021` | `134.434` | `true` | `ver=8.95 draft=0.812 com=0.215 ms`, `pf=[[1087,1855.1],[723,2789.2]]` |
| 4 | `b16_wo2def_b` | `16 / 256` | `{}` | `9397.25` | `435.872` | `459.111` | `435.928` | `32.27` | `true` | 默认 `WO_R16_MODE=2` 基准 |
| 5 | `b16_wo1_b` | `16 / 256` | `HERD_ROCM_WO_R16_MODE=1` | `9648.92` | `424.504` | `445.608` | `424.531` | `31.222` | `true` | 低于默认 `=2` |
| 6 | `b16_q9_pfmeta` | `16 / 256` | `HERD_ROCM_U4_PQ256_PF_META=1` | `9433.35` | `434.204` | `457.486` | `434.223` | `32.193` | `true` | 保持默认 OFF |
| 7 | `b16_ar_ring` | `16 / 256` | `HERD_ROCM_SYM_TP3_AR_RING_STAGGER=1` | `9485.85` | `431.801` | `457.196` | `431.811` | `32.137` | `true` | 保持默认 OFF |
| 8 | `b16_moe_presum` | `16 / 256` | `HERD_ROCM_SYM_TP3_MOE_PRESUM_FULLCU=1` | `9420.03` | `434.818` | `458.221` | `434.83` | `32.205` | `true` | 保持默认 OFF |
| 9 | `b16_b4rms` | `16 / 256` | `HERD_ROCM_SYM_TP3_AR_GR_NORM_BATCH4_RMS=1` | `9416.29` | `434.991` | `458.076` | `435.022` | `32.187` | `true` | 保持默认 OFF |
| 10 | `b16_n9_fin64` | `16 / 256` | `HERD_ROCM_GR_FINISH_64CTA=1` | `9447.66` | `433.546` | `457.097` | `433.558` | `32.148` | `true` | 保持默认 OFF |
| 11 | `b16_p5_per32h` | `16 / 256` | `HERD_ROCM_MOE_R16_PER32_H=1` | `9471.85` | `432.439` | `455.532` | `432.457` | `31.971` | `false` | 慢且输出不等，保持默认 OFF |
| 12 | `b16_gdn_sync` | `16 / 256` | `HERD_ROCM_GDN_PF_NORM_OUT_SYNC_OPT=1` | `9435.38` | `434.111` | `456.405` | `434.138` | `32.081` | `true` | 保持默认 OFF |
| 13 | `b16_wo2def_c` | `16 / 256` | `{}` | `9460.44` | `432.961` | `455.471` | `432.972` | `32.021` | `true` | 默认 `WO_R16_MODE=2` 尾锚 |
| 14 | `kl_b16_mode1` | `16 / 8` | `HERD_ROCM_WO_R16_MODE=1` | `2891.4` | `44.269` | `46.801` | `44.278` | `6.098` | `true` | KL 对照参考 |
| 15 | `kl_b16_mode2` | `16 / 8` | `{}` | `2824.91` | `45.311` | `47.855` | `45.315` | `6.463` | `true` | KL 对照候选 |

   - **全词表 KL（`/tmp/accept_71_w2/kl_b16_wo2_vs_wo1.json`）**：`{"rows": 128, "vocab": 248320, "mean_kl": 0, "max_kl": 0, "top1": 1.000000, "top1_eq": 128, "max_abs": 0, "nonfinite": 0}`。`HERD_ROCM_WO_R16_MODE=2` 确认保持默认 ON；其余被测 Wave 2 开关全部保持默认 OFF。

3. **Wave 3 兼容性、真 1M 与 16 位置 32K 召回（`/tmp/accept_71_w3/`）**：
   - **正交兼容与互斥矩阵（`compat_w3.py.out`，`DONE_COMPAT 10 / 10`，全 `dmesg_d=[0, 0]`、`kfd_post=[]`）**：
     - 7 项正向组合全部 `rc=0` 且 `bdone == batch`：`b2_sota4_mtp_dc`（`82.21s`）、`b4_sota4_mtp_dc`（`82.5s`）、`b2_tq4k3v_sota_mtp`（`81.86s`）、`b2_fp16kv_q8_mtp`（`82.48s`）、`b2_sota4_p2p1_tt1`（`81.52s`，确认 `BAR2-P2P Direct All-to-All ready (fmt=fp16, pingpong=1, pf_tiktok=1, p2p=1`）、`b1_vmm_sota4_lookup3`（`81.92s`）、`b2_raw_fp16_gdn`（`81.51s`，确认 `Raw-FP16 0-KL state active`）。
     - 3 项 fail-closed 互斥护栏全部按预期拦截：`mutex_tq_fp16_fail`（`rc=1`, `turboquant-kv requires --kv q8_0`）、`mutex_fp16kv_bfla_fail`（`rc=-6`, `HERD_ROCM_QSA_FP16_KV=1 is incompatible with HERD_BFLA, HERD_HACHI, or HERD_TURBOQUANT_DIAG_Q8`）、`mutex_fp16kv_unset_fail`（`rc=-6`, `HERD_ROCM_QSA_FP16_KV=1 requires HERD_TQ_KV=saw4k4v`）。
   - **真 1M 探测（`probe_tp3_true_1m_par.json`，`rc=0`，`dmesg_d=[0, 8]` 仅 correctable AER，`kfd_post=[]`，`vram_leak_mib={"card1": 0.0, "card2": 0.0, "card3": 0.0}`）**：
     - `16384`: `ttft_ms=7664.5`, `pf_tps=2137.6`, `dec_tps=201.49`, `wall_s=7.81`
     - `65536`: `ttft_ms=26688.3`, `pf_tps=2455.6`, `dec_tps=183.2`, `wall_s=26.85`
     - `1048544`: `ttft_ms=810196.5`, `pf_tps=1294.2`, `dec_tps=111.56`, `wall_s=810.47`（峰值 VRAM：`card1 12022.59 / free 4345.41 MiB`，`card2 14926.29 / free 1441.71 MiB`，`card3 12144.65 / free 4223.35 MiB`）
     - post-1M `16384`: `ttft_ms=6506.9`, `pf_tps=2517.9`, `dec_tps=202.89`, `wall_s=6.65`
   - **16 位置 32K 针刺召回（`recall_16pos.json`，`mode=unique_english_needle_in_32k_haystack`，`rc=0`，`dmesg_d=[0, 2]`，`kfd_post=[]`）**：`dense` **`14/16`**（失手 `idx=0 ns=256 code=08642086`、`idx=15 ns=30976 code=06284062`）；`cfgC_020_020` **`15/16`**（仅失手 `idx=0`，优于 `dense`）。

#### `.50` 1× RX 6800（`6f8c62ed` / `352ca53b`）Waves 1–3 实测

1. **Qwen4 `B=4`（1M）、32K 召回、Sage-A1.5 32K/63K 与 Inkling2 smoke（全 `rc=0`、`dmesg_d=[0, 0]`、`vram_delta=0.0`、`kfd_post=[]`）**：

| 配置 (`tag`) | `ready_s` | `pf_ms` (`pf_tps`) | `dec_ms` (`dec_tps`) |  drafts / 其他 |
|---|---:|---|---|---|
| `q4_b4_sota4_w` | `49.5` | — | — | `comb=122.58`, `wall=16674.5ms`, `toks=2044` |
| `q4_b4_none_w` | `27.1` | — | — | `comb=36.88`, `wall=55427.3ms`, `toks=2044` |
| `q4_rec_sota4` | `23.34` | `16997.0` (`1926.9`) | `3905.4` (`131.1`) | `386/398`, `ok=true` (`7 3 9 4 1 8 2 6 .`) |
| `q4_rec_gm` | `16.7` | `80502.7` (`406.8`) | `18479.2` (`27.71`) | `432/436`, `ok=true` |
| `q4_rec_none` | `25.14` | `27108.4` (`1208.2`) | `14046.6` (`36.45`) | `438/440`, `ok=true` |
| `sage_rec_none` | `227.64` | `31070.1` (`1054.1`) | `7963.2` (`64.3`) | `164/252`, `ok=true` |
| `sage_rec_saw4` | `18.11` | `28832.6` (`1135.9`) | `6178.0` (`82.87`) | `141/243`, `ok=true` |
| `sage_rec_tq3v` | `12.53` | `27269.4` (`1201.1`) | `6199.3` (`82.59`) | `150/243`, `ok=true` |
| `sage_rec_tq43` | `12.6` | `28029.5` (`1168.5`) | `6031.3` (`84.89`) | `176/274`, `ok=true` |
| `sage63k_none` | `12.66` | `93078.7` (`676.8`) | `620.5` (`103.14`) | `56/56`, `385 MiB` free |
| `sage63k_saw4_off` | `12.76` | `86008.4` (`732.5`) | `479.3` (`133.53`) | `56/56`, `730 MiB` free |
| `sage63k_saw4_on` | `12.87` | `41657.0` (`1512.4`) | `438.1` (`146.09`) | `56/56`, `730 MiB` free |
| `sage63k_tq3v_on` | `12.9` | `53289.7` (`1182.2`) | `436.3` (`146.69`) | `56/56`, `602 MiB` free |
| `inkling2_smoke` | `110.53` | `688.4` (`11.6`) | `495.0` (`32.32`) | `16` gen / `8` prompt, `6493 MiB` free |

2. **Sage-A1.5 全词表 KL（`herd-sage-logits`, `--vocab 248320`, `samples=17`；输入 MD5 `p512.txt=d6e4eee9933da5dc7f4626366587137d`, `p6144.txt=97f3725f52508b69cc0075d58eb6e168`；参考输出 MD5 `p512_none.bin=41ffeb9056f1b7167f56e3954ce4f917`, `p6144_none.bin=cf6768bd6e63297eb925256baa723c82`）**：
   - `p512 tq3v`: `rc=1, dt=16.0, mean_kl=0.0756368827 max_kl=0.507384969 top1_match=1 (17/17)`
   - `p512 tq43`: `rc=1, dt=16.0, mean_kl=0.15293645 max_kl=1.91449844 top1_match=1 (17/17)`
   - `p512 saw4`: `rc=1, dt=16.0, mean_kl=0.121685864 max_kl=1.7871353 top1_match=1 (17/17)`
   - `p6144 tq3v`: `rc=0, dt=18.4, mean_kl=0.00723743781 max_kl=0.0425474215 top1_match=1 (17/17) | PASS`
   - `p6144 tq43`: `rc=1, dt=18.8, mean_kl=0.0243898597 max_kl=0.179037796 top1_match=1 (17/17)`
   - `p6144 saw4`: `rc=1, dt=18.7, mean_kl=0.0145714218 max_kl=0.0733580388 top1_match=1 (17/17)`

3. **`.50` CTest 与未通过/跳过项定性（`total=262, prev_passed=218, to_run=41 -> passed=38, failed=3`, `ple_parity` 因缺外部 `Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf` Skip）**：
   - `poly_qwen4_test`（`#104`）：**纯上游单测**（`third_party/upstream/engine/cmake/strata_poly.cmake:466-470` 仅编 `src/poly/{qwen4_test,qwen4,kernels}.cu`，不链接任何 `herd` 库）；复跑（`rc=8`, `2.67s`）确认 `FAIL q4_moe_combine_gr_write r mismatch (rows=1 sc=0 tap=0): diff=1.19e-07`，其余 6 项子测试全 PASS（`gr_kernels`, `ple_kernels`, `qsa_kernels`, `gdn_step_sigmoid`, `gdn_decode_fused`, `gr_fused_gemv_and_swiglu`），系 `third_party/upstream/engine/src/poly/qwen4_test.cu:866` 要求逐位相等 `if (rr != rf)` 所致。
   - `conversation_copy_streams_test`（`#85`）：**纯上游单测**（`features/` 与 `cmake/` 0 命中）；`third_party/upstream/engine/src/core/conversation_copy_streams_test.cpp:99` 断言 CUDA 口径 `used <= (16ll << 20)`（`16 MiB`），ROCm/HIP 7.17 首次 copy stream+event 实占 `204944 KiB`。
   - `herd.batch_copy_draft_qwen4_pod_vision`（`#171`）：**已修复并实卡通过**。原失败根因为测试脚本竞态——`pod1_b4_multislot_bco` 初始 `BGEN max_new=24` 在进入第 206 行 `done: set[int] = set()` 前即完成，且前置循环丢弃了 `BDONE` 事件（引擎本身经 `ssh-kunweiz-87` 复验 4 槽正常 `EXIT_RC: 0, KFD_AFTER: []`）。已在 `features/batch-copy-draft/tests/qwen4_pod_vision_test.py` 修复（提前初始化 `done`、`max_new 24 -> 64`、全前置循环记录 `BDONE`、优雅 `SIGTERM` 清理与失败 stderr 输出），本地 `--self-test` PASS 并同步至 `.50`/`.71`（`rsync -rcni` 均为空）；`.50` 实卡复跑 **`PASS`**（`1/1 Test #171: herd.batch_copy_draft_qwen4_pod_vision ... Passed 201.57 sec`，`PASS: qwen4 combinatorial prefill-over-decode + BCO + error-recovery + orthogonal stack verified`，`KFD_BEFORE: []`、`KFD_AFTER: []`）。

4. **`sage270k`（512K 上下文 / 16 GiB RX 6800 边界结项）**：
   - W2 `sage270k_saw4_bfla`：`loaded in 12.4 s` / `ready for requests (context 524288)` 后在 VMM 分配阶段触发 `rc=-6` `[herd-vmm] hipMemCreate failed: status=2 (out of memory) device=0 chunk=27 bytes=2097152`。
   - W3 `sage270k_saw4_bfla_leap_r1024` 与 `sage270k_saw4_bfla_noleap_r512` 均因 `.50` HDD 冷加载超时（`rc=-15 ready_timeout`）；其中 `noleap_r512` 已输出 `loaded in 114.0 s` 与 `ready for requests (context 524288)` 后触达探针超时。按收敛原则不再加开调优轮次，如实标记为 16 GiB VMM / HDD 冷加载受限。
   - **收尾清理**：`.50` 已删除 51 项临时文件/目录（`/tmp/sage_*`, `/tmp/fast_kl_diag*`, `/tmp/ws_*`, `/tmp/rerun_r14b.log`, `/tmp/kl_rows{,.cpp}`, `/tmp/kl2{,.cpp}`, `/tmp/kl_scan{,.cpp}`, `/tmp/p512_dq8_400.bin`, `/tmp/det_{n1,n2,kvreg1,kvreg0}.bin`），复核 `REMAINING: []`、`KFD_AFTER: []`（保留 `/tmp/accept_50_w*` 审计日志）；`.71` `KFD` 为 `EMPTY`。
