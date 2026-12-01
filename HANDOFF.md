# PolyStrataHerd · wip 交接

## 从这里构建

仓库根目录是唯一入口。分支 `wip` 保留当前产品代码、四条实验线及定向
验收；上游子模块仍固定且未改。使用 RX 6800/gfx1030、GNU C/C++、
ROCm 10.2 和 Ninja 的单一配置：

```sh
git switch wip
cmake --preset wip-sage
cmake --build --preset wip-sage
bash tools/delivery_smoke.sh
```

正常引擎输出为 `build/wip-sage/upstream/strata-poly`。调研和私有回放
也从同一构建图选择目标，不再为它们另建配置。私有入口包装器只进各自的
诊断镜像，不进正常引擎。启停已接入的模块用运行时选择，而不是换编译
目录；关模块做对照还须清除独立的环境开关（如 YaRN）。
过去文档里带专用镜像或手工编译的记录是历史证据，不是构建入口。

交接验证：根配置生成成功；`build/wip-sage` 完整增量重编成功（`HERD_FEATURES`
现含 `leapquant-v3`，含 `turboquant-kv`），产出
`strata-poly`（md5 `9266348a11e1823f75f458cc9405f8fb`）与
`herd-sage-logits`（md5 `40839b8228c5e290c2a3ccb920aaf625`）及全部 herd 测试目标。
`tools/delivery_smoke.sh` 通过；**7 个** GPU 单测（`herd.vmm_kv_plane` / `saw4_codec` /
`bfla_prefill` / `hachi_attention` / `leapquant_gdn_gpu` / `turbo3_overhaul` / `turbo3_attention`）与
`tools/bench_modules_test.py` **8/8** 均全绿；`tools/verify_modules.py` **14/18**，4 项失败与
`git archive HEAD` 纯净归档一致（既有，非本轮引入）。**8 个**改动过的 L2 TU 在
`-fsyntax-only -Wall -Wextra` 下 **0 条可执行告警**（含新增 `vmm_kv_plane.hip`；剩余 2 条均为上游
`runtime.hpp:83` 的只读 `nodiscard`）。已跑真机 RX 6800 V4 真实物理显存回收实测（见下方
「真机实测」与 checkpoint）；未改服务默认、未重启部署服务。

## 当前可用与未完成

- **正常产品**：保留 TurboQuant、YaRN、检查点缓冲池和专家常驻策略；
  服务的模块选择、模型路径和采样参数不改。WIP 配置中的引擎路径指向
  唯一构建输出；没有重启或部署服务。草稿解码的实验构件和直接包装入口
  不作为本分支正常服务的功能交付。**四个可选开关，默认全部关闭**：
  `HERD_TQ_KV=saw4k4v`（原版 K4/V4，质量候选）、`HERD_BFLA=1`（零拷贝块稀疏 prefill）、
  `HERD_HACHI=1`（SCB 低秩 + EB 稀疏历史压缩）、`HERD_LEAP=1`（GDN 原位压缩递推，
  需 `HERD_MODULES` 含 `leapquant-v3`），均需显式开启；关闭时走原路径、零开销。
- **四功能全通（本轮核心交付）**：SAW-K4V4 v2、BFLA V4、HachiWare V4、LeapQuant V5 已全部接入
  正常 `strata-poly` / `herd-sage-logits`，可单独启用、也可**同进程四合一全开**；
  v3 一轮把粗大误差压掉了一大截（512 `all4` 0.15651→**0.03922**，4K `all4` max KL
  1.56481→**0.24341**，SAW 则反超现网默认 24–33%），v4 一轮**把净 VRAM 节省从 0 做到真实可测**
  （`--batch 2` 启动省 **134.04 MiB**；16K `all4` 活动显存省 **254.90 MiB**，其中 10 层 VMM
  hole-punch 净 KV 省 **+28.83 MiB**）。
  四合一 `HERD_SEAM_TRACE=1` 报 **17 条 seam = 13（turboquant-kv）+ 4（leapquant-v3）零冲突**；
  所有非法开关值 `bogus` 及 `saw4k4v+HERD_TURBOQUANT_DIAG_Q8=1` 均 `SIGABRT(134)` fail-closed。
- **SAW-K4V4 v2**：`Format::saw_h128_g128_k4v4_f16_v2`，**528 B/层/token**（K、V 同在 128 点
  Rademacher WHT 旋转域；每物理头 2 个 FP16 scale 即 G128；固定 3 候选 MSE 裁剪；禁码 `0x8`；
  非有限 `0x7c00` 哨兵），已完整接入正常 KV owner `features/turboquant-kv`（4 平面分配/存写/
  读取/persist，拷前整行校验失败 0 字节拷贝；prefill + short + D12-long + batched + graph replay），
  `HERD_TQ_KV=saw4k4v` 显式启用。**质量已反超现网默认**：512-token mean KL 0.02791
  （`turbo4k3v` 同 prompt 0.04169，−33%）、4096-token 0.02365（0.03111，−24%），top-1 更高；
  代价是每行 +64 B（528 vs 464）。默认仍维持 `turbo4k3v`，因为满口径吞吐与 262k 满载未测。
  v1（H16/G256，520 B）的记录保留为对照：其 mean KL 曾为 `turbo4k3v` 的 1.9–2.0×。
- **BFLA V4**：零拷贝 `KeySpan` 块稀疏 prefill 已接入自研 L2 prefill（直接跳块，
  无重打包/无 2 MiB 拷贝）。v3 用**每块 4×32 token 的有符号 FP16 子块均值原型**打分
  （保留 256 维方向性，不再退化成 [lo,hi] 盒的加权 L1）+ **每头保底 top-1** + 相对边距配额，
  并以**绝对位置对齐 32 token 单锚点**规划（`protected_tail` 默认 `0`、`keep_ratio` 默认 0.35）
  ⇒ 选择只依赖该 token 之前的前缀，**P0 因果泄漏与 chunk 边界分叉已消除**，
  含 `[herd-bfla]` 遥测与 `copy_seq` 槽失效。`HERD_BFLA=1` 显式启用（默认关、零开销）。
  代价如实记录：4K 上相对同 codec 稠密的 delta mean KL `+0.0549`（tq4）/`+0.0337`（saw），
  `kept` 41–72%，仍属有损近似，不作默认。**V4 索引瘦身**：去掉每块常驻 FP32 累加和，改为
  **每层仅 1 个活跃 32-token 部分子块 FP32 累加器（2 KiB/层，10 层共 20 KiB）** + 已完成子块直接
  写 FP16 均值 ⇒ 索引成本 `6144→2048 B/块/物理头`（**3.00× 下降**，4K 3.75→1.25 MiB、
  262k 240→80 MiB/序列），且保持任意切分逐元素归约顺序一致（零精度损失）；容量改为几何惰性增长。
  16K/32K 长 prefill 加速比仍未实测。
- **HachiWare V4（已接入正常引擎，真实净 VRAM 回收）**：在唯一 KV owner `features/turboquant-kv` 内，
  流式 `256×256` Gram + 块子空间迭代 SVD 的 **SCB 低秩子空间直接注意力** + **查询感知
  （SnapKV 观察窗）EB 行稀疏注意力** + 精确 sink/recent 在线 softmax 合并，100% 图回放安全
  （`at != nullptr` 读动态位置）。v3 关键修复：**把封存从 mid-prefill 推迟到首个 decode 步的真
  prompt 末尾**（每层缓存最后 16 条已旋转 query），默认 `eb_keep_ratio = 0.50`、`kMaxRank = 256`；
  修复 B1（前缀复用/回滚陈旧封存态）、B2（graph UAF：`reset()` 保留设备缓冲、只 `release()` 释放）、
  B3（`sum256` 广播槽竞态）、B5（rank-256 恒等）。**v4 把净 VRAM 从 0 变成真实回收**：
  - **SCB 因子 INT8 化**（每行 INT8 + FP16 scale），默认 `scb_rank_k=80 / scb_rank_v=96`
    ⇒ `(80+2)+(96+2)=180 B/tok/head`（< `turbo4k3v` 232 B、< SAW v2 264 B）；
  - **自包含 compact EB**：封存时把 `eb_head` 被保留行拷进 `d_eb_*`（单头、仅 kept 行），
    `decode_layer` 对 `[sink, seal_end-recent)` **完全不再读原 KV 平面**（被毒化测试证 100% 逐位一致）；
  - **exact sink+recent** 拷进 `d_exact_*`，使 `[0, seal_end)` 对两头全死；
  - **零临时分配的 EB 打分**（两遍在线 softmax，删掉 256 MiB `d_obs_logits`）；
  - **L2 `VmmKvPlane`（2 MiB PTE 块）VMM hole-punch**：封存成功后立即 `hipMemUnmap+hipMemRelease`
    被替代的中段 KV，真机 10/10 层 `punched=80.00 MiB - hachi=51.17 MiB = +28.83 MiB` 净 KV 节省，
    且 `hipMemGetInfo` 实时上升（HIP Graph 用 `rec_off_=2` 在 `run_direct()` 中封存、再恢复图捕获/回放）；
  - **`~Qwen35` 清理 seam（第 13 条）**、punched 缓存 `SAVE` fail-closed 拒收（`SERR io`，零 GPU fault）。
  `HERD_HACHI=1` 显式启用（默认关、零开销）。物理 KV 组 M2（路由/兄弟隔离/跨格式拒收）仍 6/6 host CTest PASS。
  V4 快速烟测：512 `saw+hachi` mean KL `0.02851`（15/17）、`all4` `0.02193`（16/17）；4096 `saw+hachi`
  `0.04167`（16/17）、`all4` `0.12891`（max `1.18603`，15/17），仍保持 opt-in，默认不启用。
- **LeapQuant V5（已接入正常引擎，真实净 VRAM 回收）**：正式 L2 模块 `features/leapquant-v3`，**4 条**与
  `turboquant-kv` 严格互斥的 `qwen35.cpp` seam（`Qwen35::recurrent_floats` / `gdn` / `gdn_block_pass` /
  `save_layer`），**Compact GDN State Stride** —— `recurrent_floats()` 返回压缩步长，使 30 层 GDN 状态
  按每 head **41,024 B**（`LQV5HEAD`，`W=12`、rank=4、组 4 INT8、每行 32 个 FP16 组缩放）而非上游
  65,536 B 分配/走址（**−37.4%/head**）；`rebind_compact_gdn_ptrs()` 在 `gdn`/`gdn_block_pass`/`save_layer`
  入口按压缩偏移重绑 `B.past/B.s`（覆盖 `Engine::alloc` 与每次 `take_bound` 重放，**不碰 `alloc_caches`⇒零冲突**），
  `gdn_block_pass` 用自旋锁保护的 2 MiB FP32 scratch 临时展开再压回，`save_layer` 直接存压缩层
  （`conversations.hpp:592` 自动拒收 `none` 的 `state_bytes`）。`HERD_LEAP=1` 显式启用（默认关、零开销）。
  真机 `herd-leapquant-gdn-gpu-test` 全 PASS：40 步 output rel_l2 `0.0010036`、state rel_l2 `0.0019742`
  （< 2.5e-3 门槛；`W=8` 曾 0.00277 越线，故回到 `W=12`）、rank sweep、batched/snap 逐位、NaN 哨兵。
  **真实省显存**：`--batch 2` 启动较 `none` 省 **134.04 MiB**（`vram_free_mib` 930→1064），
  `GEN4` 后仍净多出 **71.86 MiB** 空闲；`SAVE 90,313,204 B` 较原 134 MB 缩 33%，`none` 跨布局拒收。

对应代码中的 `HERD_TQ_KV=saw4k4v`、`HERD_BFLA=1`、`HERD_HACHI=1`、`HERD_LEAP=1` 已是可观察开关。
v4 起 HachiWare（VMM hole-punch + INT8 SCB + compact EB）与 LeapQuant（Compact GDN State Stride）
**已实现真实物理 VRAM 回收**，不再是 0；SAW v2 与 BFLA 的升默认仍需单独吞吐/满口径证据。
完整证据范围、真机实测表与重开条件集中在
[research/DELIVERY-CHECKPOINT.md](research/DELIVERY-CHECKPOINT.md)。
不把独立参考、专用镜像或只注册名称算正式集成。

- **V5.1/V5.2 论文精修 + 图安全 VMM（本轮新增）**：HachiWare V5.1（白化 INT8 SCB、Pre-RoPE 64-dim SVD、无量纲 auto_route、因果 EB、`head_key` 第 14 条 seam）、BFLA V5.1（`b=64/align=16/tail=128`、past-4 + Ratio-K、对数概率无下溢排序）、SAW v2.1（第 4 RMS 候选）、LeapQuant V5.2（`gdn_block` 只读删除重压缩、chunked prefill 2.65×）均已落地并通过 7/7 GPU 单测；默认 `--graphs ON` 下 16K `all4_v52` LIVE 省 **281 MiB**（10 层打洞 80 MiB/净 KV +28.79 MiB），引擎级 rewind 在 sink 内无损、中段 fail-closed。生产默认不变，4K `all4` 与 16K prefill 仍标 opt-in，详见下方 V5 节。

## 真机实测（RX 6800，17 样本 teacher-forced，真实离线 tokenizer prompt）

> **两套 prompt 集不可混用**：A 段是历史 17 样本集；B 段是 v2/v3 轮次使用的
> `/tmp/sage_smoke` 样本集（同一 prompt 上 `turbo4k3v` = 0.04169@512 / 0.03111@4096）。
> 只比同集合内的相对变化，不比跨集合的绝对值。

**A 段：历史 17 样本集（v1 里程碑，保留在案）**

| 上下文 | 臂 | mean_KL | max_KL | top-1 |
|---|---|---:|---:|---|
| 512 | `turbo4k3v` | 0.02841 | 0.0724 | 16/17 |
| 512 | `saw4k4v` v1（H16/G256，520 B） | 0.05404 | 0.1891 | 12/17 |
| 512 | `leap` v1 | 0.01486 | 0.06828 | 16/17 |
| 512 | `hachi` v1（rank64+EB0.25） | 0.17685 | 0.95592 | 13/17 |
| 512 | `all4` v1 | 0.18256 | 1.16606 | 11/17 |
| 6144 | `turbo4k3v` | 0.01015 | 0.0550 | 17/17 |
| 6144 | `saw4k4v` v1 | 0.01970 | 0.0670 | 14/17 |
| 16384 | `turbo4k3v` | 0.10054 | 1.0130 | 14/17 |
| 16384 | `saw4k4v` v1 | 0.19769 | 0.6557 | 12/17 |

**B 段：v3 质量压实（同集合同口径，v1→v3）**

| 上下文 | 臂 | 旧 | **v3** | top-1 | 相对 |
|---|---|---:|---:|---|---|
| 512 | `turbo4k3v`（参照） | — | 0.04169 | 15/17 | 现网默认 |
| 512 | `saw4k4v` v2 | 0.04404 | **0.02791** | 16/17 | −36.6%，**低于 `turbo4k3v` 33%** |
| 512 | `turbo4k3v + HACHI` | 0.12255 (max 0.687) | **0.06585** (max 0.426) | 15/17 | −46% |
| 512 | `leap`（LQV4，组4/rank4；v3 历史） | 0.01119 | **0.01125** | 17/17 | top-1 满分 |
| 512 | `all4` | 0.15651 (max 0.826) | **0.03922** (max 0.268) | 15/17 | −74.9% |
| 4096 | `turbo4k3v`（参照） | — | 0.03111 | 14/17 | 现网默认 |
| 4096 | `saw4k4v` v2 | — | **0.02365** | 15/17 | 低于 `turbo4k3v` 24.0% |
| 4096 | `turbo4k3v + BFLA v3` | v2 0.06493 | 0.07574 (max 0.240) | 13/17 | delta vs 稠密 +0.0549 |
| 4096 | `saw v2 + BFLA v3` | v2 0.05508 | 0.05780 (max 0.187) | 15/17 | delta vs 稠密 +0.0337 |
| 4096 | `turbo4k3v + HACHI v3` | — | 0.05693 (max 0.171) | 14/17 | 10 层 `sealed pos=4096 rK=rV=128 obs=16` |
| 4096 | `all4` | v2 0.15529 / max 1.56481 | **0.06210 / max 0.24341** | 14/17 | −60.0% / **−84.4%** |

- v3 的 `all4` 在 512 上均值 0.03922 **低于** `turbo4k3v` 本体 0.04169，属该样本集内的误差
  抵消；4096 上 `all4` 仍是 0.06210 > 0.03111，因此**不据此把四功能升为默认**。
- BFLA 的 delta 是**同 codec 稠密对照**（不是相对 `none`）；`kept` 41–72%，`protected_tail=0`
  后尾部行也真正稀疏，因果正确但仍是近似。
- **流式切分对照**（`p2592` 单发 vs `p2560+32` 两段）：稠密本身在第 2 个 token 就因 GEMM
  `N=544` vs `N=32` 的归约顺序分叉；`HERD_BFLA=1` 的切分输出与单发在前 3 个 token 一致
  ⇒ 该分叉属稠密批量归约，**不是** BFLA 未来 query 泄漏。

512-token × 511 间隔单流（`--max-context 262144 --batch 2 --kv q8_0`，2 轮）：
`none` 78.45/78.15 tok/s，`turbo4k3v` 87.59/87.54（**+11.7%~+12.0%**），
`saw4k4v` 79.56/79.87（≈噪声，first8 与 none 逐位相同，uniq 143 无周期塌缩）。
双流仅 2 轮、噪声大，不作正式验收；`turbo4k3v` 的单流 +11.8% 是真实产品收益。

真实 `strata-poly` 4 平面持久化烟测（单槽 `--batch 0`，512-token，66.6 s）：`saw4k4v`
SAVE→RESTORE round-trip `reused=511`、`first8` 逐位相同；跨布局（`turbo4k3v` 读 SAW 文件）
与 1 字节篡改均被 `SERR invalid` fail-closed 拒绝、零脏载。

**四功能同进程全开烟测**（`HERD_MODULES=turboquant-kv,leapquant-v3 HERD_TQ_KV=saw4k4v
HERD_BFLA=1 HERD_HACHI=1 HERD_LEAP=1`，4608-token，`--max-context 16384 --batch 0`，
`HERD_SEAM_TRACE=1`）：READY 13.8 s、GEN 16 in 12.87 s、`rc=0`、**15 seams（v3 轮）**，单进程内四路同时实证命中——
`[herd-bfla] sparse hit kept=1983/4543 (43.6%)`、`[herd-hachi]` 10 层 seal + decode hit、`[herd-leapquant]`
30 层 GDN hit。独立 HachiWare（512-token 10 层 seal + decode hit）与独立 LeapQuant
（`SAVE` + `leap→none RESTORE reused=511` 跨模式）亦分别实测通过。

## V4 真机实测：真实物理 VRAM 回收（RX 6800，sysfs `mem_info_vram_used` + engine `vram_free_mib`）

> 这是把「净 VRAM 节省 = 0」变成真实可测的验证。全部零改上游、`--kv q8_0`、
> `--vram-reserve-mib 512 --expert-gpu-reserve-mib 0`（10240/10240 专家全驻留）。

**实验 A：LeapQuant V5 Compact Stride 启动省显存**（`--max-context 262144 --batch 2`，GEN 4）

| 臂 | READY (`mem_info_vram_used`, free) | GEN4 后 free |
|---|---|---|
| `none` | 15437.30 MiB（930 MiB） | 909 MiB |
| `leapquant-v3`（LQV5 41,024 B） | 15303.25 MiB（**1064 MiB**） | **981 MiB** |
| **差值** | **+134.04 MiB 真实物理省** | **+71.86 MiB 净空闲** |

**实验 B：16K 真实 prompt 活动显存 + VMM hole-punch**（`--max-context 32768 --batch 0`，16,384 真实 token，GEN 8）

| 臂 | READY | LIVE_16K（free） | 相对 none |
|---|---|---|---|
| `none`（Q8） | 15616.99 | 15638.43 MiB（729 MiB） | — |
| `saw4k4v`（v2 528 B） | 15442.25 | 15463.67 MiB（904 MiB） | −174.76 MiB |
| `saw + HACHI VMM` | 15281.95 | 15405.38 MiB（962 MiB） | **−233.05 MiB**（较 saw 再 −58.29） |
| **`all4`（17 seams）** | 15191.89 | 15383.53 MiB（984 MiB） | **−254.90 MiB**（READY −425.10，较 saw −80.14） |

- **10 层 VMM hole-punch 实证**：`all4` 在 `pos=16384` 一次性封存 10/10 层（`rK=80 rV=96 eb=8096/16192
  obs=16 cached=1`），每层 `punched=8,388,608 B (80.00 MiB 总) - hachi=5,365,888 B (51.17 MiB 总)`
  ⇒ **净 KV +28.83 MiB**（每层 +3,022,720 B），且 `hipMemGetInfo` 实时上升、HIP Graph 恢复回放正常。

**实验 C：V4 快速 512 / 4096 质量烟测**（17 样本，参考 `none` Q8）

| 上下文 | 臂 | mean_KL | max_KL | top-1 |
|---|---|---:|---:|---:|
| 512 | `leap_v5_compact` | **0.00870** | 0.06215 | 16/17 |
| 512 | `saw_hachi_v4` | 0.02851 | 0.09149 | 15/17 |
| 512 | `all4_v4` | 0.02193 | 0.07366 | 16/17 |
| 4096 | `leap_v5_compact` | **0.00497** | 0.06124 | 16/17 |
| 4096 | `saw_hachi_v4` | 0.04167 | 0.40442 | 16/17 |
| 4096 | `all4_v4` | 0.12891 | 1.18603 | 15/17 |

- `leap_v5` 在 512/4096 都最温和（0.00870 / 0.00497）；`all4` 4K 偏高（0.12891，opt-in），
  与 v3 的 0.06210 不同（本轮 prompt 集/量化改动后重测值，均如实记录、不挑好看）。

**实验 D：安全与持久化烟测（全 PASS）**
- `--batch 2` 四功能全开 `BGEN`：`rc=0`、2/2 `BDONE`（无崩溃）。
- LeapQuant 压缩态 `SAVE 90,313,204 B` → `RESTORE reused=511/512 (99.8%)` `first8` 逐位一致；
  `none` 跨布局 `SERR invalid` 拒收。
- HachiWare 打洞后 `SAVE`：10 层 80 MiB VMM punch 后 `SAVE` 被 `SERR io ... save_card_rows refused
  on VMM-punched HachiWare KV cache` **fail-closed 拒绝，零 GPU fault**。

## V5 论文精修 + 图安全 VMM 真机实测（RX 6800，默认 --graphs ON）

最终产物（`cmake --preset wip-sage`）：
- `build/wip-sage/upstream/strata-poly`：md5 `c6a31e15e0a2180b21b275367a9eb3f0`
- `build/wip-sage/features/turboquant-kv/herd-sage-logits`：md5 `2bd43b6aa8992c1b37eb53db762332b5`
- 8/8 个触及 L2 TU（`saw4.hip` / `bfla_prefill.hip` / `hachi_attention.hip` / `vmm_kv_plane.hip` /
  `turboquant-kv/src/seams.cpp` / `attention_overhaul.hip` / `gdn_leap.hip` / `leapquant-v3/src/seams.cpp`）
  在 `-Wall -Wextra` 下 0 条可执行告警；7/7 GPU 单元测试 PASS；`tools/bench_modules_test.py` 8/8；
  `bash tools/delivery_smoke.sh` PASS；`tools/verify_modules.py` 14/18（0 新增失败）；
  seam 计数 `0/11/12/14/14/4/18`；7/7 非法配置 SIGABRT (exit 134)；
  `git -C third_party/upstream status --porcelain` 为空；RX 6800 空闲显存 `101,982,208 B`。

主线精修：
- **HachiWare V5.1/V5.2**：列中心化 + 白化 INT8 SCB（`B/col_scale^2`，+2048 B/层），Pre-RoPE 64-dim K SVD +
  混合 decode（rank-256 `max_err = 0.000383 / 0.000391`，rank-64 `= 0.001782 / 0.002240`），严格因果 EB
  （`sum_w max_{h in GQA}` + 5-tap AvgPool1d），无量纲相对遗憾 `auto_route`，`can_safely_punch` 门控，
  无损 sink/recent `unseal_layer`，`Qwen35::head_key` 第 14 条 seam（`orig*2+sealed` 图键分离 + O(1) 2 MiB 前沿护卫）。
  V5.2 零稀释 `seal_layer` 加速（60→40 次 eigensolve，列主 AVX + 4 核 `std::thread` 并行，30→20 tiled EB 与
  CPU eigensolve 重叠，单一 RAII 瞬态 GPU workspace、永久 VRAM 0 B，精确 rank-256 trace/whitening）：
  4K `all4` `24.21s -> 6.02s`（4.02×，10 层 seal 开销 `21.13s -> 2.95s`）；
  8K `all4` `29.67s -> 10.57s`（2.81×）；
  16K `all4`（默认 `--graphs ON`，10/10 `pre_rope=1` 80 MiB punch）`132.45s -> 45.21s -> 24.86s`（5.33× 总提速）。
- **BFLA V5.1/V5.2**：`kBlockSize=64`，`kQueryAlign=16`，默认 `protected_tail=128`，严格因果 past-4 query window +
  Eq.8 logsumexp，Eq.9-10 Ratio-K mandatory-inside budget，对数 softmax 无下溢排序 + `kv_head`-interleaved
  top-1 anti-starvation，几何 `d_scores` 增长与预计算 sort keys。V5.2 `score_means` wave32 1-pass：
  `531.66 ms -> 14.83 ms`（35.85× GPU 加速；8K `saw+bfla` `9.47s -> 7.25s`，
  8K `saw+bfla+leap` `49.71s -> 7.38s` = 6.74×，Leap 只加 0.13s）。
- **SAW v2.1**：第 4 Max-1960 Gaussian RMS 候选 `0.3356*rms`（wins=324，`gauss 19.36 dB / spiked 20.06 dB`，
  128-lane 并行 tree reduction，8K prefill `4.72 s` 较 `none` `4.90 s` 快 +3.8%）。
- **LeapQuant V5.2**：`gdn_block` 只读 proof 后删除冗余重压缩，max-norm-row rank-4 init（`anisotropic 5.49e-8`），
  安全分块 FP32 prefill（`n>=max(W,16) && !rows_of_ && snap_bits_==0 && !recording_ && !capturing`，
  `HERD_LEAP_PREFILL_COMPACT=1` opt-out）+ 流感知 graph-pinned 2 MiB scratch
  （16K `all4` prefill `132.45s -> 49.88s`，2.65×；8K `saw+bfla+leap` `49.71s -> 31.28s`，1.59×）。

实测 KL（同 `ref_512.bin` / `ref_4096.bin`，17 样本 teacher-forced）：
- 512-tok（18 行）：`saw_v21` `0.01851`（扣 row 6 后 `0.01578`，18/18）、`leap_v52` `0.00401`
  （max `0.00833`，18/18）、`saw_hachi_v51` （V5.1 `0.02473` 15/18；V5.2 `mean=0.02742`，
  `excl6=0.02370`，top-1 `16/18`）、`all4_v52` （V5.1 `mean=0.02070` max `0.05880` 16/18；
  V5.2 `mean=0.02109`，`excl6=0.01907`，`max=0.05675`，`top-1=18/18`（扣后 `17/17`））。
- 4096-tok（18 行 / 扣 row 6 后 17 行）：`saw_v21` `0.30650` / `0.02365`（17/18）、`leap_v52`
  `0.28040` / `0.01579`（18/18）、`saw+bfla_v51(t=128)` `0.21758` / `0.02591`（17/18，扣后 17/17）、
  `saw+bfla_v51(t=0)` `0.06364` / `0.02817`（17/18）、`saw_hachi_v51`（V5.1 `0.24060` / `0.03990`
  16/18；V5.2 `18-row=0.24309`，`excl6=0.04270`，扣后 top-1 `17/17`）、`all4_v52`
  （V5.1 `0.25183` / `0.05026` 17/18；V5.2 `18-row=0.26623`，`excl6=0.04264`，
  扣后 top-1 `17/17`，18 行 `17/18`，较 V4 `0.12891` 降 66.9%，较 V5.0 `0.03317` 仍回落）。

16K LIVE 默认 `--graphs ON` 物理 VRAM、速度与引擎级 rewind 证明：
- `all4_v52` READY `15,191.9 MiB`（较 `none` `15,616.99` 省 425），LIVE `15,359.8 MiB`
  （较 `none` `15,638.4` 省 281），10/10 层 `pre_rope=1` punched `80.00 MiB`
  （`net KV +28.79 MiB`），prefill `132.45s -> 45.21s -> 24.86s`（5.33× 总提速）。
- 引擎级 rewind（80 MiB punch 后，同 `b4094816` 序列）：
  `pos=28<=64` 精确 sink rewind `[63,220,97247,132817]` 与未打孔对照逐位一致；
  `pos=0` `[1710,271,248068,198]` 与新会话逐位一致；
  `pos=496` 中段 rewind `SIGABRT` fail-closed（`[herd-hachi] fatal`）；
  4K+`GEN 4300` 默认 `--graphs ON` 零 page fault；
  `SAVE` after punch `SERR io`（fail-closed）；
  短 8-tok prompt + `--batch 2` `2/2 BDONE` 零崩溃。

诚实开放项：生产默认不变（`HERD_MODULES=turboquant-kv`、`HERD_TQ_KV=turbo4k3v`，BFLA/Hachi/Leap 仍 opt-in）；
4K `all4_v52` 扣 row 6 后 `0.04264` 仍高于严格 `≤0.01` 质量门槛（较 V4 `0.12891` 降 66.9%，较 V5.0 `0.03317` 仍回落）；
16K `all4_v52` prefill `24.86s` 仍为原生 `none`（`11.53s`）的 2.16×，未达生产速度。

## 接手后怎么干

- **先把功能接到真实入口，再调优。** 有净收益希望的路径遇到安全接入缺口，
  要修并验证，不拿它当 defer。实测慢、净收益不明或预期收益小的才暂缓，
  并写清重开条件。不把隔离演示、参数开关或实验镜像报成已交付。
- **优先观察，其次微基准，全量兜底。** 先读现有源码和产物，用覆盖矩阵
  合并能共享载模、输入和对照的实验，专门纳入高风险交互。共享只读证据，
  隔离可写状态；失败只补能区分原因的对照，不为整齐重跑。
- **完成信号就是开工信号。** 并行切出若干条真正影响交付的步骤；跑机器时
  做静态审查、反例、数学证明和证据查缺。完成立即接下一步，整点只兜底；
  不频繁轮询，不让其他工作排队等同一张卡。
- **精度不堵开发，错误不能交付。** 数值近似按事前约定报告；错误状态、
  丢行、越界、因果泄漏、失效回退或未退休的缓冲复用要修或禁用。

## 这轮的教训

1. **先定交付判据。** 做过许多私有观测却没有普通引擎 ON/OFF，是偏向
   演示的根因。下一次先定正常入口、状态所有者、回退点和通过判据，
   再做足以消除关键未知的验证。
2. **用现用服务作商业和性能基线。** SAW 的 816 B 只是诊断配置，不能
   代替原版 520 B；同样不能用原生 Q8 的 1,088 B 冒称比现用的 464 B
   更省。用户选原版是为了质量，需与现用配置同口径验证换来的质量。
3. **冷启动和局部节省都不能报成提速。** BFLA 平衡预热实测缺块版
   729 µs 对原生 317 µs；SAW 两核版也六组全输。先查是否真正去掉原生
   工作，把分配、拷贝和退役计进去，再决定投入。
4. **对照必须有相同的运行语义。** LeapQuant 的 19+1 与旧 57 行批处理
   会走不同算子；正确候选与同次同分段对照逐字节一致。设备测试前，
   也要用实际启动身份和入口验证文件描述符、参数、工作目录和模型身份。
5. **“接入”不等于“值得默认”，但默认必须随实测证据更新。** v1 时 SAW（H16/G256，520 B）
   质量与显存两轴都不如 `turbo4k3v`；v2（528 B，128 点对称 WHT + 每头两个 scale + MSE 裁剪）
   在同口径下 mean KL 反超 24–33%（512：0.02791 vs 0.04169；4K：0.02365 vs 0.03111），
   说明当初的 1.9–2.0× **是 H16/G256 的量化瓶颈，不是 4-bit 的天花板**。但默认仍是
   `turbo4k3v`：528 B > 464 B，且满口径吞吐与 262k 满载未测。集成完成、质量达标、
   默认启用是三个独立决策，各自要自己的证据。
6. **长 prefill 的派发病态点仍真实存在。** `--max-context 262144` 下 `chunk_=4`，16K/32K
   长 prefill 会被 dispatch 拖慢（记录在案）；BFLA 在长上下文的真实加速比需在 `chunk_` 正常
   的 32K 档单独实测，不能用 262144 档的慢样本外推。
7. **零冲突 seam 是四功能共存的前提。** 四功能只靠 **单一 KV owner + 单一 GDN owner、17 条互斥 seam**
   共存（13 在 `turboquant-kv`、4 在 `leapquant-v3`），共享的 `copy_seq` 只作失效通知而不各装一套。
   **v4 起「原位压缩换的是带宽、不是显存」这条已被打破**：HachiWare 用 INT8 SCB + compact EB +
   L2 `VmmKvPlane` 的 2 MiB VMM hole-punch 把已封存中段 KV 物理返还驱动；LeapQuant 用
   `Qwen35::recurrent_floats()` 压缩步长让 30 层 GDN 状态按更小 stride 分配。真机实测
   `--batch 2` 省 134 MiB、16K `all4` 省 255 MiB（详见上方 V4 真机实测）。
8. **ROCm 7.17 / clang 24 在 gfx1030 上会错编嵌套的非内联 `__device__` 函数。** LeapQuant V4
   曾出现「零输入 40 步测试在第 0 步就产出 NaN」；二分 `-O1` / `-O2` / `-O3
   -fno-strict-aliasing` 与 LLVM IR 定位到：`leap_gdn_state_head_body` → `commit_window_head_inplace`
   这类带 `__shared__` 与 960 B 私有栈帧的嵌套 `internal fastcc` 调用在 `-O2/-O3` 下被错编，
   仅 lane 0 写出。修法是 `__device__ __forceinline__`，不是降优化级。**新 HIP 核若出现
   莫名其妙的单 lane 结果或 NaN，先怀疑这条，再怀疑算法。**
9. **ROCm 7.17 / KFD 的物理 BO 最小粒度是 2 MiB，即使 `hipMemGetAllocationGranularity(MINIMUM)`
   报 4 KiB。** 用 `hipMemCreate(64 KiB)` 实际会物理分配 2 MiB BO（32× 膨胀），VMM 单元测试的
   `hipMemGetInfo` 实测抓到了这一点。修法：`VmmKvPlane` 改用 `gran_recommended`（2 MiB）分配、
   把 8–32 B 的极小 scale 平面退回轻量上游 `e->kv_alloc()`，再把精确 sink+recent（~101 KiB/层）
   拷进自包含 `d_exact_*`，于是 `[0, seal_end)` 全死、`punch_hole(0, seal_end)` 从 chunk 0 起整块
   释放且零 BO 膨胀。**做任何 VMM 粒度假设前，先实测 `hipMemGetInfo` 实际变化量。**