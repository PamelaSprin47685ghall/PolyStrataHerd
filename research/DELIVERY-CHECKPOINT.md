# 私有验证交接：四功能全通后的真实接入状态与诚实缺口

## 当前状态：SAW-K4V4 v2.1 / BFLA V5.1 / HachiWare V5.1 / LeapQuant V5.2 四功能已全部接入正常引擎（V5 论文精修 + 图安全 VMM 默认 --graphs ON 已验证，v4 真实物理 VRAM 回收已完成）

四条主线本轮的真实状态如下（全部零改上游，`git -C third_party/upstream status --porcelain` 为空）：

- **四功能全通**：SAW-K4V4 v2、BFLA V4、HachiWare V4、LeapQuant V5 均已从 `strata-poly` /
  `herd-sage-logits` 正常入口接入，运行期用 `HERD_TQ_KV=saw4k4v` / `HERD_BFLA=1` /
  `HERD_HACHI=1` / `HERD_LEAP=1`（后者需 `HERD_MODULES` 含 `leapquant-v3`）显式启用，关闭则走原路径。
  **四合一全开报 18 条 seam（14 在 `turboquant-kv`，含 `head_key`；4 在 `leapquant-v3`），零冲突**；
  Hachi 关（`bfla_no_hachi`）为 17 条（13 + 4）。
  默认仍是 `turbo4k3v`，BFLA/HACHI/LEAP 关闭。
- **v3 压实的净效果（同集合，17 样本）**：512 `all4` mean KL 0.15651→**0.03922**、
  4K `all4` max KL 1.56481→**0.24341**；SAW v2 0.02791@512 / 0.02365@4K，两点都低于
  `turbo4k3v`（0.04169 / 0.03111）；LeapQuant 0.01125@512、top-1 17/17。
- **v4 真实物理 VRAM 回收（不再为 0）**：LeapQuant V5 Compact GDN State Stride（41,024 B/head，
  `--batch 2` 启动省 **134.04 MiB**，GEN4 后净空闲 **+71.86 MiB**）+ HachiWare V4
  （INT8 SCB `rK=80/rV=96` + compact EB + 自包含 exact sink/recent + 零临时 EB 打分 +
  L2 `VmmKvPlane` 2 MiB VMM hole-punch）。16K `all4` 活动显存较 `none` 省 **254.90 MiB**
  （较 `saw` 再省 **80.14 MiB**），10 层打洞净 KV **+28.83 MiB**（`punched 80.00 − hachi 51.17`），
  `hipMemGetInfo` 实测实时上升，HIP Graph 回放正常。
- **计交付的标准不变**：正常入口、显式 ON/OFF、真实定向验收。只测通过不等于集成；
  默认启用与正式性能验收另计，且不得以微测替代。

> 本轮前序：`/inspector.code_audit` 查出的 5 项 P1 缺陷已修复并复验——
> `saw4.hip` 非有限输入 fail-closed（NaN/Inf → `0x7c00` 哨兵）；BFLA `Engine::copy_seq`
> 槽失效（第 12 条 seam，仅 `HERD_BFLA=1` 或 `HERD_HACHI=1` 时注册）与 `[herd-bfla]` 稀疏命中遥测；
> `tools/bench_modules.py` 全量 `env -u` 隔离；HachiWare `FactorizedHeadBank::publish_with_format`
> 跨格式拒收接线（拷前零部分写入）。v4 前序另有 `/inspector.vram_kv_vmm_v2`（上游 VMM 触点全图、
> `e->kv_`/`e->bufs_` 仅由 `kv_alloc` 创建）、`/inspector.vram_gdn_state`（GDN 状态 61.58 MiB/copy 账本、
> `recurrent_floats()` 为 out-of-line 虚函数）、`/reviewer.vmm_probe`（RX 6800 VMM 支持、
> 中段 hole-punch 实测返还物理字节）三份决定性勘察。

## 最终验收（K-029 实测 / K-030 同步；下列 md5 与门禁为当前状态，文中 `14/18` 等为历史轮次记录）

原始证据：`/tmp/polystrata_final_e2e/{none,bfla_no_hachi,all4}.log` + `summary.json`（同一二进制）。

- 二进制：`build/wip-sage/upstream/strata-poly` md5 `8f4d349f0cea12d1f6d292759131bbfe`；
  `cmake --build build/wip-sage --target strata-poly -j4` 无待办、exit 0。
- 上游：`git -C third_party/upstream status --porcelain` 为空，HEAD `d62dfacbe185dfbb447e79c5fb1091ae189afc64`。
- 运行卫生：RX 6800 空闲基线显存 `101,982,208 B`（本卡复测仍为该值），无残留 `strata-poly`；
  三臂 `exit 0` 后的终态显存分别为 `none` `128,573,440 B`、`bfla_no_hachi` `101,982,208 B`、
  `all4` `101,982,208 B`（仅 `none` 未完全回到基线，如实记录，不作「三臂均回基线」的断言）。
- **自动门禁 88/88 PASS**：`tools/verify_modules.py` **18/18**、`bench_modules_test.py` 8/8、
  baseline 4/4、TurboQuant GPU 8/8、LeapQuant 23/23、HachiWare 23/23、core/BFLA 4/4；
  另 3/3 关模块 0-seam 检查（`none`=0、`bfla_no_hachi`=17、`all4`=18 seam 零冲突）。

真机 16K 三臂（RX 6800，`--max-context 32768 --kv q8_0 --vram-reserve-mib 512
--expert-gpu-reserve-mib 0 --batch 0`；每臂 `GEN 16` → `GEN 1` 预热 → `GEN 16`，`reused=0` 全程重读 16,384 token）：

| 臂 | 冷 prefill (ms) | 冷 decode (ms → tok/s) | 冷 drafts | 暖 prefill (ms) | 暖 decode (ms → tok/s) | 暖 drafts | READY VRAM (B) | 冷活动 (B) | 暖活动 (B) | 退出终态 (B) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `none` | 11489.8 | 129.5 → 123.55212355212355 | 14/14 | 13707.8 | 171.2 → 93.45794392523365 | 13/18 | 16375607296 | 16398147584 | 16398213120 | 128573440 |
| `bfla_no_hachi` | 13129.5 | 346.9 → 46.122801960219086 | 14/14 | 15544.2 | 440.7 → 36.30587701384162 | 13/18 | 16097964032 | 16166207488 | 16166273024 | 101982208 |
| `all4` | 16717.4 | 568.5 → 28.14423922603342 | 14/14 | 18727.4 | 743.8 → 21.511158913686476 | 13/18 | 15929851904 | 16105189376 | 16105283584 | 101982208 |

- VRAM 换算（与上表同一字节数，2 位小数）：READY 15,617.01 / 15,352.21 / 15,191.89 MiB；
  冷活动 15,638.49 / 15,417.30 / 15,359.11 MiB；暖活动 15,638.55 / 15,417.36 / 15,359.20 MiB；
  退出终态 122.62 / 97.26 / 97.26 MiB；空闲基线 `101,982,208 B` = 97.26 MiB。
- 三臂冷、暖两次 `GEN 16` 的 first16 全部与 native 逐位一致
  （`2,18202,2495,450,39,13936,9306,288,558,220,113927,271,550,220,124843,101706`）；
  每臂冷/暖两条 `DONE` 行的 16 个 token 完全相同，`reused=0`（全程重读 16,384 token）。
- 同条件对比（冷对冷、暖对暖；基线为 K-027 同一 16K 协议、Split-K 之前，
  `/tmp/polystrata_t059_verify/all4.json`）：`all4` 冷
  `21.598272138228946 → 28.14423922603342 tok/s`（+30.3%）、暖
  `14.751982297621243 → 21.511158913686476 tok/s`（+45.8%）；K-029 曾把暖 `21.511` 与冷 `21.598`
  直接相比而判负，配对同条件后冷、暖两个条件均为改善。更早预热记录
  `15.163002274450339 tok/s`（`/tmp/polystrata_t059_verify/no_graph_evict/all4.json`）对本次暖为
  +41.9%。冷 `28.144` 对旧预热 `15.163` 的 +85.6% 属跨条件，不作提速结论。
- `all4` prefill `16717.4 ms`（冷）/ `18727.4 ms`（暖）对历史生产日志 `24.857 s` 为
  −32.7% / −24.7%，但配对同条件仍是 `none` `11489.8 ms` 的 1.45×、`none` 暖 `13707.8 ms` 的 1.37×
  ⇒ 未达生产速度，保持 opt-in。
- `all4` 相对 `none`：READY −445,755,392 B（−425.11 MiB）、冷活动 −292,958,208 B（−279.39 MiB）、
  暖活动 −292,929,536 B（−279.36 MiB）。

**粗大误差修复（已完成并复验）**

- `K-012` LeapQuant：FP16 残差尺度下溢时，原先被舍入成 0 的 scale 又被替换成 1，抹掉了可表示的
  小值；改为保留下溢后的可表示值 + GPU 回归。`K-020` 受控 A/B（固定输入、每步重建状态、5 预热 +
  60 次 HIP event、正/反两序）确认只保留 paired reduction 与两处 FP16 修正（`readout.hip` 未改）；
  23/23 CTest 通过，GPU 输出 rel_l2 `0.00100165` / state rel_l2 `0.00194163`。
- `K-014` HachiWare：INT8 收窄前先饱和、非法观察窗几何直接拒绝驱逐、删除不可达 Q8-V unseal 路径；
  FP64 稠密重建 rank 80/96 最大误差 `6.60e-8`（`n_rot=64`）/ `8.15e-8`（`n_rot=256`）。
- `K-025`/`K-027` HachiWare：rewind 可能命中嵌入旧封存几何/路由/指针的录制图键，unseal 一步又可能
  复用普通稠密图绕过直接封存；修复在 `seams.cpp:425-429`（rewind 丢弃封存相关录制）与 `:465-476`
  （区分 dense / seal-pending / sealed 图键），并把 SCB 均值与 EB 打分的跨块 FP32 累加改为固定顺序
  归约（`hachi_attention.hip:347-390, 525-543, 2256-2262, 2312-2319`）。回归
  `hachi_attention_test.cpp:933-1019` 实测 `PASS: cold and remapped Hachi reseals decode bit-exactly`；
  上表三臂即冷/暖一致性的活体验证。

**论文复杂度削减（已完成）**

- `K-013` BFLA 打包稀疏 prefill：同 tile 内 80 次 QK + 80 次 WV 调度并为 1+1（16 Q × 16,384 键、
  保留 5,120、80 个不连续 run），稀疏注意力 `5.074 → 0.902 ms`（**5.63×**）；单 tile 聚合
  `QK 2.943 → 0.065 ms`、`WV 0.888 → 0.769 ms`、合计 `3.831 → 0.835 ms`。BFLA 原型改 INT8 有符号
  子块均值：`32 → 16.25 B/token`（10 层 `80 → 40.625 MiB`；16K `524,288 → 266,240 B`，实测含
  score scratch `542,720 → 282,624 B`）；score/weight 共 tile，5,120 键 × 16 Q × 16 heads 口径
  `10 → 5 MiB`（另有界行映射：本例 20 KiB、上限 128 KiB）。
- `K-014` HachiWare 封存工作区：`17,106,944 → 2,623,488 B/层`（17.11 → 2.62 MB，**−84.7%**）；
  16K 暖封存中位 `277.163 → 265.263 ms`、GPU decode `26.627 → 24.421 ms`（单层隔离测量）。
- `K-028` HachiWare Split-K FlashDecoding：4K `59.961 → 5.770 ms`/10 层步（**10.39×**）、
  16K `243.356 → 22.364 ms`（**10.88×**）；单 slice 工作区 524,256 B、两槽 1,048,512 B（< 1 MiB）。
- `K-011`/`K-020` LeapQuant 受控 A/B/C（A=`67e81b9`、B=两处 FP16 修正、C=当前核），首序/反序
  decode `0.032111/0.031617`、`0.031933/0.036825`、`0.034638/0.030247 ms`；prefill
  `4.433128/4.432358`、`4.745153/4.742823`、`4.611852/4.611438 ms`：decode 属噪声，
  prefill C 快于 B、慢于 A，如实保留。

**诚实残留（未关闭）**

- `T-019` HachiWare `HERD_HACHI_AUTO_ROUTE` 只是运行期路由控制（比较两物理头的 SCB 解释方差与
  EB 保留率），不消费离线校准分数、不认证 calibrated map、不实现论文 anchor refresh/active budget。
- `T-032` prompt 末 token（prompt-terminus）的封存/规划边界口径仍是开放项，本轮未重测、未裁决。
- `T-035` LeapQuant 论文 Eq.7 key-row smoothing 的 §8.2 消融门未做（须先 smoothing on/off 与
  量化轴/粒度消融；128 FP16 key-row 因子 = `+256 B/head`，41,024 → 41,280 B/head，+0.624%）。
- `T-063` 16K 稠密 SAW4 的 top-2 logit 间距窄（`2` 与 `271` 之间 margin 很小），确定性/边界容错
  仍需专门证据。
- 生产默认不变（`HERD_MODULES=turboquant-kv`、`HERD_TQ_KV=turbo4k3v`，BFLA/Hachi/Leap opt-in）。

## 本轮已验证范围（逐主线，四功能均已在正常引擎）

| 主线 | 已验证范围 | 集成状态 | 诚实边界 / 重开条件 |
|---|---|---|---|
| SAW-K4V4 **v2**（H128/G128，528 B/层/token） | 唯一 KV owner `features/turboquant-kv` 内 4 平面分配/存写/读取/persist（拷前整行校验，失败 0 字节拷贝；非有限 `0x7c00` 哨兵）；prefill + short + D12-long + batched `attn_rows` + graph replay；K/V 同在 128 点 Rademacher WHT 旋转域、每物理头 2 个 FP16 scale、固定 3 候选 MSE 裁剪、禁码 `0x8`；`herd-saw4-codec-test` PASS（gauss 19.31 dB / spiked 20.00 dB）、`herd-turbo3-overhaul-test` PASS（含 KeySpan parity）、`herd-turbo3-attention-test` PASS；11 条 seam | **已接入** `HERD_TQ_KV=saw4k4v`（默认仍 `turbo4k3v`） | **质量已反超现网默认**（同集合同口径）：512 mean KL 0.02791 vs `turbo4k3v` 0.04169（−33%）、4096 0.02365 vs 0.03111（−24%），top-1 更高；v1（H16/G256，520 B）曾为 1.9–2.0×。代价：528 B > 464 B（+64 B/层/token，@262144 ≈ +160 MiB），且满口径吞吐/262k 满载未测 ⇒ 升默认需这两项验收。 |
| BFLA **V4**（零拷贝块稀疏 prefill） | `attend_prefill_turbo3` 内 `KeySpan{k0,m}` 子块循环直接跳块（无 K/V 重打包、无 2 MiB D2D 拷贝）；**每块 4×32 token 有符号 FP16 子块均值原型**打分（保留 256 维方向性，取代退化为 L1 的 [lo,hi] 盒）+ **每头保底 top-1** + 相对边距配额；**绝对位置对齐 32 token 单锚点**规划（`protected_tail` 默认 0、`keep_ratio` 0.35）⇒ 支持集只依赖该 token 之前的前缀，P0 因果泄漏与 chunk 边界分叉消除；`[herd-bfla]` 遥测 + `copy_seq` 槽失效；`herd-bfla-prefill-test` PASS（因果前缀不变、有符号针、每头 top-1、非有限 fail-closed、增量==单发、2048 B/块/头预算断言）。**V4 索引瘦身**：去掉每块常驻 FP32 累加和，改为每层 1 个活跃 32-token 部分子块 FP32 累加器（2 KiB/层，10 层 20 KiB）+ 已完成子块直写 FP16 均值 | **已接入** `HERD_BFLA=1`（默认关，零开销） | <4096 key 安全稠密回退。4K 上相对同 codec 稠密的 delta mean KL `+0.0549`（tq4）/`+0.0337`（saw），`kept` 41–72% ⇒ 功能与因果正确，但仍是**有损近似**，不作默认。索引成本 **6144→2048 B/块/物理头（3.00× 下降）**（4K 3.75→1.25 MiB；262k 240→80 MiB/序列），保持任意切分逐元素归约顺序一致（零精度损失），容量改几何惰性增长。16K/32K 长 prefill 加速比**未实测**；262144 配置命中 `chunk_=4` 派发病态点。 |
| HachiWare **V4**（SCB 低秩 + 查询感知 EB + VMM 打洞） | 唯一 KV owner 内：流式 `256×256` Gram（16×16 上三角分块）+ 确定性块子空间迭代 SVD 的 **SCB 直接注意力** + **查询感知（SnapKV 观察窗）EB 行稀疏** + 精确 sink/recent 在线 softmax，100% 图回放安全；**封存推迟到首个 decode 步的真 prompt 末尾**（每层缓存最后 16 条已旋转 query，HIP Graph 借 `e->rec_off_=2` 在 `run_direct()` 封存再恢复捕获/回放）；默认 `eb_keep_ratio=0.50`、`kMaxRank=256`；修复 B1/B2/B3/B5；**V4 真实净 VRAM 回收**：SCB 因子 INT8 化（`rK=80/rV=96` ⇒ 180 B/tok/head < tq4 232 B、< SAW 264 B）+ 自包含 compact EB（`d_eb_*` 单头仅 kept 行，被毒化测试证 mid 段 0 读原 KV）+ exact sink/recent（~101 KiB/层）进 `d_exact_*` + 零临时两遍 EB 打分（删 256 MiB `d_obs_logits`）+ L2 `VmmKvPlane` 2 MiB VMM `hipMemUnmap+hipMemRelease` 打洞（封存后 `punch_hole(0, seal_end)`）+ `~Qwen35` 第 13 条清理 seam；`herd-hachi-attention-test` PASS（rank-256 恒等 SAW4 0.000384 / Turbo4 0.000366、毒化 mid 逐位、net-bytes < raw-mid、图回放）；M2 物理组 6/6 host CTest PASS | **已接入** `HERD_HACHI=1`（默认关，零开销） | **真实净 VRAM 回收（不再为 0）**：16K 真实 prompt 时 10 层打洞 `punched 80.00 − hachi 51.17 = +28.83 MiB` 净 KV，`hipMemGetInfo` 实时上升、HIP Graph 回放正常；`saw+hachi` 活动显存较 `saw` 再省 **58.29 MiB**、较 `none` 省 **233.05 MiB**。质量：V4 快测 512 `saw_hachi` 0.02851（15/17）/ 4K 0.04167（16/17），4K `all4_v4` 0.12891（max 1.18603，15/17）⇒ 仍作 opt-in，升默认需同口径质量与满载吞吐证据。punched 缓存 `SAVE` fail-closed（`SERR io`，零 GPU fault）。 |
| LeapQuant **V5**（GDN Compact State Stride） | 正式 L2 模块 `features/leapquant-v3`，**4 条**与 `turboquant-kv` 严格互斥的 `qwen35.cpp` seam（`Qwen35::recurrent_floats` / `gdn` / `gdn_block_pass` / `save_layer`）；**Compact GDN State Stride**：`recurrent_floats()` 返回压缩步长，30 层 GDN 状态按每 head **41,024 B**（`LQV5HEAD`，`W=12`、rank=4、组 4 INT8、每行 32 FP16 组缩放）而非上游 65,536 B 分配/走址（**−37.4%/head**）；`rebind_compact_gdn_ptrs()` 在 gdn/gdn_block_pass/save_layer 入口按压缩偏移重绑 `B.past/B.s`（覆盖 `Engine::alloc` 与 `take_bound` 重放，不碰 `alloc_caches`⇒零冲突）；`gdn_block_pass` 用自旋锁保护 2 MiB FP32 scratch 展开再压回，`save_layer` 直接存压缩层；真机 `herd-leapquant-gdn-gpu-test` PASS（40 步 output rel_l2 0.0010036、state 0.0019742 < 2.5e-3、rank sweep、batched/snap 逐位、NaN 哨兵 `0x7e00`、暂存复用）；30 层冷归档 host 2/2 + 全部已构建 host 15/15 | **已接入** `HERD_MODULES=...,leapquant-v3 HERD_LEAP=1`（默认关，零 seam 零开销） | **真实净 VRAM 回收（不再为 0）**：`--batch 2` 启动较 `none` 省 **134.04 MiB**（`vram_free_mib` 930→1064），GEN4 后仍净空闲 **+71.86 MiB**；`SAVE 90,313,204 B`（较原 134 MB 缩 33%）→ `RESTORE reused=511/512` `first8` 逐位一致，`none` 跨布局 `SERR invalid` 拒收。质量：V4 快测 512 mean KL 0.00870（max 0.06215，16/17）、4096 0.00497（16/17），四功能里最温和。**注意 ROCm 7.17 / clang 24 gfx1030 会错编嵌套非内联 `__device__`（须 `__forceinline__`）。** |
| （历史）BFLA V2 / HachiWare v1 / LeapQuant V3 | 已被上表的 V4/V5 行取代；v2→v3 的原始记录保留在 `HANDOFF.md` A 段与 git 历史中。 | — | — |

## 本轮新增：V4 真实物理 VRAM 回收实测（RX 6800，sysfs `mem_info_vram_used` + engine `vram_free_mib`）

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
  ⇒ **净 KV +28.83 MiB**（每层 +3,022,720 B），`hipMemGetInfo` 实时上升、HIP Graph 恢复回放正常。

**实验 C：V4 快速 512 / 4096 质量烟测**（17 样本，参考 `none` Q8）

| 上下文 | 臂 | mean_KL | max_KL | top-1 |
|---|---|---:|---:|---:|
| 512 | `leap_v5_compact` | **0.00870** | 0.06215 | 16/17 |
| 512 | `saw_hachi_v4` | 0.02851 | 0.09149 | 15/17 |
| 512 | `all4_v4` | 0.02193 | 0.07366 | 16/17 |
| 4096 | `leap_v5_compact` | **0.00497** | 0.06124 | 16/17 |
| 4096 | `saw_hachi_v4` | 0.04167 | 0.40442 | 16/17 |
| 4096 | `all4_v4` | 0.12891 | 1.18603 | 15/17 |

- `leap_v5` 在 512/4096 都最温和；`all4` 4K 偏高（0.12891，opt-in），与 v3 的 0.06210 不同（本轮
  prompt 集/量化改动后重测值，均如实记录、不挑好看）。

**实验 D：安全与持久化烟测（全 PASS）**
- `--batch 2` 四功能全开 `BGEN`：`rc=0`、2/2 `BDONE`（无崩溃）。
- LeapQuant 压缩态 `SAVE 90,313,204 B` → `RESTORE reused=511/512 (99.8%)` `first8` 逐位一致；
  `none` 跨布局 `SERR invalid` 拒收。
- HachiWare 打洞后 `SAVE`：10 层 80 MiB VMM punch 后 `SAVE` 被 `SERR io ... save_card_rows refused
  on VMM-punched HachiWare KV cache` **fail-closed 拒绝，零 GPU fault**。

**硬件教训（新增，不得删）**：ROCm 7.17 / KFD 的物理 BO 最小粒度是 **2 MiB**，即使
`hipMemGetAllocationGranularity(MINIMUM)` 报 4 KiB——`hipMemCreate(64 KiB)` 实会物理分配 2 MiB BO
（32× 膨胀，VMM 单测的 `hipMemGetInfo` 实测抓到）。修法：`VmmKvPlane` 用 `gran_recommended`（2 MiB）分配、
极小 scale 平面退回轻量上游 `e->kv_alloc()`、exact sink+recent 拷进 `d_exact_*` 使 `[0, seal_end)` 全死、
`punch_hole(0, seal_end)` 从 chunk 0 整块释放且零 BO 膨胀。**做任何 VMM 粒度假设前先实测 `hipMemGetInfo` 实际变化量。**



## 本轮真机 RX 6800 实测（17 样本 teacher-forced，真实离线 tokenizer prompt）

参考为原生 `none`（Q8_0）。`herd-sage-logits --max-context 16384/32768/... --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`，
`compare_logits.py --vocab 248320`，门槛 mean_KL≤0.01 / max_KL≤0.1 / top1≥0.95。

> **两套 prompt 集不可混用**：A 段为历史 17 样本集；B 段为 v2/v3 轮次的 `/tmp/sage_smoke`
> 样本集（同 prompt 上 `turbo4k3v` = 0.04169@512 / 0.03111@4096）。只比同集合内的相对变化。

**A 段：历史 17 样本集（v1 里程碑）**

| 上下文 | 臂 | mean_KL | max_KL | top-1 | 相对 none |
|---|---|---:|---:|---|---|
| 512 | `turbo4k3v` | 0.02841 | 0.0724 | 16/17 | — |
| 512 | `saw4k4v` v1（H16/G256，520 B） | 0.05404 | 0.1891 | 12/17 | ≈1.90× turbo4k3v |
| 512 | `leap` v1 | 0.01486 | 0.06828 | 16/17 | 比 turbo4k3v 更贴近 none |
| 512 | `hachi` v1（rank64+EB0.25，min_seal 256） | 0.17685 | 0.95592 | 13/17 | 短 prompt 漂移大 |
| 512 | `all4` v1 | 0.18256 | 1.16606 | 11/17 | 有限、无 NaN/Inf |
| 6144 | `turbo4k3v` | 0.01015 | 0.0550 | 17/17 | — |
| 6144 | `saw4k4v` v1 | 0.01970 | 0.0670 | 14/17 | ≈1.95× |
| 6144 | `turbo4k3v + BFLA(0.25)` v2 | 0.01841 | 0.1145 | 16/17 | +0.01693 |
| 6144 | `saw4k4v + BFLA(0.25)` v2 | 0.02866 | 0.1122 | 16/17 | +0.03293 |
| 16384 | `turbo4k3v` | 0.10054 | 1.0130 | 14/17 | — |
| 16384 | `saw4k4v` v1 | 0.19769 | 0.6557 | 12/17 | ≈1.97× |

**B 段：v3 质量压实（同集合同口径，旧 → v3）**

| 上下文 | 臂 | 旧 | **v3** | top-1 | 相对 |
|---|---|---:|---:|---|---|
| 512 | `turbo4k3v`（参照） | — | 0.04169 | 15/17 | 现网默认 |
| 512 | `saw4k4v` v2（528 B） | 0.04404 | **0.02791** | 16/17 | −36.6%，低于 `turbo4k3v` 33% |
| 512 | `turbo4k3v + HACHI` | 0.12255 (max 0.687) | **0.06585** (max 0.426) | 15/17 | −46% |
| 512 | `leap`（LQV4 组4/rank4；v3 历史） | 0.01119 | **0.01125** | 17/17 | top-1 满分 |
| 512 | `all4` | 0.15651 (max 0.826) | **0.03922** (max 0.268) | 15/17 | −74.9% |
| 4096 | `turbo4k3v`（参照） | — | 0.03111 | 14/17 | 现网默认 |
| 4096 | `saw4k4v` v2 | — | **0.02365** | 15/17 | 低于 `turbo4k3v` 24.0% |
| 4096 | `turbo4k3v + BFLA v3` | v2 0.06493 | 0.07574 (max 0.240) | 13/17 | delta vs 稠密 +0.0549 |
| 4096 | `saw v2 + BFLA v3` | v2 0.05508 | 0.05780 (max 0.187) | 15/17 | delta vs 稠密 +0.0337 |
| 4096 | `turbo4k3v + HACHI v3` | — | 0.05693 (max 0.171) | 14/17 | 10 层 sealed@4096 rK=rV=128 |
| 4096 | `all4` v3 | v2 0.15529 / max 1.56481 | **0.06210 / max 0.24341** | 14/17 | −60.0% / −84.4% |

- **关键裁决（更新）**：v3 之后 SAW v2 在 512 与 4096 两点都**优于** `turbo4k3v`
  （0.02791 vs 0.04169；0.02365 vs 0.03111），说明 v1 的 1.9–2.0× 是 H16/G256 的量化瓶颈；
  但 528 B > 464 B，且满口径吞吐与 262k 满载未测，**生产默认仍是 `turbo4k3v`**。
- `all4` 在 512 上均值 0.03922 低于 `turbo4k3v` 本体，属该样本集内的误差抵消；
  4096 上仍 0.06210 > 0.03111 ⇒ 四功能继续 opt-in。
- BFLA 的 delta 是**同 codec 稠密对照**（非相对 `none`），4K 仍有损（`kept` 41–72%）。
- **流式切分对照**（`p2592` 单发 vs `p2560+32`）：稠密本身在第 2 token 因 GEMM
  `N=544` vs `N=32` 归约顺序分叉；`BFLA=1` 的切分输出与单发前 3 token 一致
  ⇒ 该分叉属稠密批量归约，不是 BFLA 未来 query 泄漏（P0 已修）。
- **HachiWare 4K 早封存缺陷**：v2 在 chunk #1（pos=1024）就用当时的观察 query 永久删掉
  50% 中段行，导致 4K `all4` max KL 1.56481；v3 推迟到真 prompt 末尾（`obs=16 cached=1`）
  后降到 0.24341。

- **`0.01` 门槛强依赖内容类别**：已商用的 `turbo4k3v` 在内容密集长续写上也越线
  （512→0.028、16K→0.101），历史 `0.00302` 是 22-token 短 prompt 口径，不是通用生产常量。
- **`leap` 是四功能里最温和的**（0.01125@512，top-1 17/17）；`hachi` 0.06585 明显高于
  `turbo4k3v`，`all4` 0.03922 虽略低但属同集合内误差抵消（4096 上仍是 0.06210 > 0.03111）
  ⇒ 均按“压缩换容量”opt-in，不作默认。

## 本轮真机 RX 6800 四功能同进程全开烟测

`HERD_MODULES=turboquant-kv,leapquant-v3 HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_HACHI=1 HERD_LEAP=1`，
4608-token 真实 prompt，`--max-context 16384 --batch 0`，`HERD_SEAM_TRACE=1`：

- READY 13.8 s、GEN 16 in 12.87 s、`rc=0`、**15 seams（v3 轮）**（12 turboquant-kv + 3 leapquant-v3，零冲突）。
- 单进程内四路同时实证命中：`[herd-bfla] sparse hit kept≈43%`、
  `[herd-hachi]` 10 层 `sealed pos=4096 rK=128 rV=128 eb=1952/3904 obs=16 cached=1` + decode hit、
  `[herd-leapquant]` 30 层 GDN hit（`window=16 rank=4`），SAW v2（528 B）路径全程生效，
  输出 16 个有效 token、无崩溃/NaN。4K `all4` mean/max KL = 0.06210 / 0.24341。
- 独立单开亦通过：HachiWare（512-token 10 层 seal + decode hit）、LeapQuant（`SAVE` + `leap→none RESTORE reused=511` 跨模式）。

## 本轮真机 RX 6800 吞吐（512 token，511 间隔，`--max-context 262144 --batch 2 --kv q8_0`，10240 专家，2 轮交错）

| 模式 | 臂 | decode tok/s（两轮） | uniq（512） | 备注 |
|---|---|---|---|---|
| 单流 | `none` | 78.45 / 78.15 | 154 | — |
| 单流 | `turbo4k3v` | 87.59 / 87.54 | 174 | **+11.7%~+12.0%** |
| 单流 | `saw4k4v` | 79.56 / 79.87 | 143 | ≈+1.4%~+2.2%（近噪声），first8 与 none 逐位相同 |
| 双并发 | `none` | 66.45 / 73.16 | — | 两轮流波动大 |
| 双并发 | `turbo4k3v` | 72.18 / 68.61 | — | — |
| 双并发 | `saw4k4v` | 65.47 / 69.74 | — | 两轮不收敛 |

- `saw4k4v` 的 512-token `uniq=143`，无 3-bit V 历史那种 period 塌缩（first8 逐位等于 none）。
- 双并发仅 2 轮、噪声大，不是正式性能验收；单流 `turbo4k3v` 的 +11.8% 是真实产品收益。
- 16K 长 prefill：262144 配置下命中文档记录的 `chunk_=4` 派发病态点（`none` TTFT 11.87 s、
  `turbo4k3v` 10.73 s，单样本），BFLA 在 16K 的有效加速比**未取得**。

## 本轮真机 RX 6800 持久化烟测（SAW 4 平面 SAVE/RESTORE）

真实 `strata-poly` 单槽（`--batch 0`，512-token 真实 prompt，`--max-context 8192`，全程 66.6 s）：

- `saw4k4v` SAVE → `SAVED 519 134428324`（session 文件 134,428,324 B）。
- 新进程 `saw4k4v` RESTORE → `RESTORED 519`、`reused=511`、`first8` 与 SAVE 端逐位相同
  （`98631 5205 97910 13540 220 103838 1710 271`）⇒ 4 平面 SAW 持久化 round-trip 真机字节正确。
- 跨布局：用 `turbo4k3v` RESTORE 同一 SAW 文件 → `SERR invalid 0 the file was saved with another
  model, engine version or --kv`（按 `row_bytes` 520≠464 fail-closed 拒绝，不崩、不脏载）。
- 1 字节篡改：翻转 payload 内 1 字节后 `saw4k4v` RESTORE → `SERR invalid 0 the file is damaged;
  the engine holds no conversation now`（fail-closed，引擎回到空会话，零脏写入）。
- LeapQuant 跨模式：`HERD_MODULES=leapquant-v3 HERD_LEAP=1` SAVE → `HERD_MODULES=none` RESTORE →
  `reused=511` 正常续写，证明原位压缩态在 `save_layer` 前解压回标准 FP32，与 `none` 双向兼容。

注：`--batch 1`/`>1` 不支持 `SAVE`/`RESTORE`（session 文件要求 `--batch 0` 单槽），属引擎语义非任一模块缺陷。

## 本轮新增：V5.1/V5.2 论文精修 + 图安全 VMM 验证（RX 6800，默认 --graphs ON）

最终产物：`build/wip-sage/upstream/strata-poly` md5 `c6a31e15e0a2180b21b275367a9eb3f0`；
`build/wip-sage/features/turboquant-kv/herd-sage-logits` md5 `2bd43b6aa8992c1b37eb53db762332b5`；
8/8 触及 L2 TU 0 条 `-Wall -Wextra` 可行告警；7/7 GPU 单测 PASS；
`bench_modules_test.py` 8/8；`delivery_smoke.sh` PASS；`verify_modules.py` 14/18；
seam 计数 `0/11/12/14/14/4/18`；7/7 非法 env SIGABRT (134)；
`third_party/upstream` 0 改动；VRAM idle `101,982,208 B`。

主线精修：
- **HachiWare V5.1/V5.2**：列中心化 + 白化 INT8 SCB（`B/col_scale^2`，+2048 B/层），Pre-RoPE 64-dim K SVD +
  混合 decode（rank-256 `max_err = 0.000383 / 0.000391`，rank-64 `= 0.001782 / 0.002240`），严格因果 EB
  （`sum_w max_{h in GQA}` + 5-tap AvgPool1d），无量纲相对遗憾 `auto_route`，`can_safely_punch` 门控，
  无损 sink/recent `unseal_layer`，`Qwen35::head_key` 第 14 条 seam（`orig*2+sealed` 图键分离 + O(1) 2 MiB 前沿护卫）。
  V5.2 零稀释 `seal_layer` 加速（60→40 eigensolve，列主 AVX + 4 核 `std::thread`，30→20 tiled EB 与 CPU
  eigensolve 重叠，单一 RAII 瞬态 GPU workspace、永久 VRAM 0 B）：4K `all4` `24.21s -> 6.02s`（4.02×，
  10 层 seal `21.13s -> 2.95s`）；8K `all4` `29.67s -> 10.57s`（2.81×）；
  16K `all4` `132.45s -> 45.21s -> 24.86s`（5.33×）。
- **BFLA V5.1/V5.2**：`kBlockSize=64`，`kQueryAlign=16`，默认 `protected_tail=128`，严格因果 past-4 query window +
  Eq.8 logsumexp，Eq.9-10 Ratio-K mandatory-inside budget，对数 softmax 无下溢排序 + `kv_head`-interleaved
  top-1 anti-starvation，几何 `d_scores` 增长与预计算 sort keys（`1.25 MiB@4K/80 MiB@262K` 不变）。
  V5.2 `score_means` wave32 1-pass：`531.66 ms -> 14.83 ms`（35.85× GPU 加速；
  8K `saw+bfla` `9.47s -> 7.25s`，8K `saw+bfla+leap` `49.71s -> 7.38s` = 6.74×，Leap 只加 0.13s）。
- **SAW v2.1**：第 4 Max-1960 Gaussian RMS 候选 `0.3356*rms`（wins=324，`gauss 19.36 dB / spiked 20.06 dB`，
  128-lane 并行 tree reduction，8K prefill `4.72 s` 较 `none` `4.90 s` 快 +3.8%）。
- **LeapQuant V5.2**：`gdn_block` 只读 proof 后删除冗余重压缩，max-norm-row rank-4 init（`anisotropic 5.49e-8`），
  安全分块 FP32 prefill（`n>=max(W,16) && !rows_of_ && snap_bits_==0 && !recording_ && !capturing`，
  `HERD_LEAP_PREFILL_COMPACT=1` opt-out）+ 流感知 graph-pinned 2 MiB scratch
  （16K `all4` prefill `132.45s -> 49.88s`，2.65×；8K `saw+bfla+leap` `49.71s -> 31.28s`，1.59×）。

同参考 KL（`ref_512.bin` / `ref_4096.bin`）：
- 512-tok（18 行）：`saw_v21` `0.01851`（扣 row 6 `0.01578`，18/18）、`leap_v52` `0.00401`（max `0.00833`，18/18）、
  `saw_hachi_v51`（V5.1 `0.02473` 15/18；V5.2 `mean=0.02742`，`excl6=0.02370`，top-1 `16/18`）、
  `all4_v52`（V5.1 `mean=0.02070` max `0.05880` 16/18；V5.2 `mean=0.02109`，`excl6=0.01907`，
  `max=0.05675`，`top-1=18/18`（扣后 `17/17`））。
- 4096-tok（18 行 / 扣 row 6 后 17 行）：`saw_v21` `0.30650` / `0.02365`（17/18）、`leap_v52`
  `0.28040` / `0.01579`（18/18）、`saw+bfla_v51(t=128)` `0.21758` / `0.02591`（17/18，扣后 17/17）、
  `saw+bfla_v51(t=0)` `0.06364` / `0.02817`（17/18）、`saw_hachi_v51`（V5.1 `0.24060` / `0.03990`
  16/18；V5.2 `18-row=0.24309`，`excl6=0.04270`，扣后 top-1 `17/17`）、`all4_v52`
  （V5.1 `0.25183` / `0.05026` 17/18；V5.2 `18-row=0.26623`，`excl6=0.04264`，
  扣后 top-1 `17/17`，18 行 `17/18`，较 V4 `0.12891` 降 66.9%，较 V5.0 `0.03317` 仍回落）。

16K LIVE 默认 `--graphs ON` VRAM、速度与引擎级 rewind：
- `all4_v52` READY `15,191.9 MiB`（较 `none` `15,616.99` 省 425），LIVE `15,359.8 MiB`（较 `none` `15,638.4` 省 281），
  10/10 层 `pre_rope=1` punched `80.00 MiB`（`net KV +28.79 MiB`），
  prefill `132.45s -> 45.21s -> 24.86s`（5.33×）。
- 80 MiB punch 后引擎级 rewind：`pos=28<=64` 精确 sink rewind `[63,220,97247,132817]` 逐位一致；
  `pos=0` `[1710,271,248068,198]` 逐位一致；`pos=496` 中段 `SIGABRT` fail-closed；
  4K+`GEN 4300` 默认 `--graphs ON` 零 page fault；`SAVE` after punch `SERR io`；
  短 8-tok + `--batch 2` `2/2 BDONE` 零崩溃。

诚实开放项：生产默认不变（`HERD_MODULES=turboquant-kv`、`HERD_TQ_KV=turbo4k3v`，BFLA/Hachi/Leap 仍 opt-in）；
4K `all4_v52` 扣后 `0.04264` 未过 `≤0.01` 门槛（较 V4 `0.12891` 降 66.9%，较 V5.0 `0.03317` 仍回落）；
16K prefill `24.86s` 仍为 `none` `11.53s` 的 2.16×，未达生产速度。

## 分类：defer与交付阻塞

只有收益不明、预期收益不足、或经对照实测更慢才列为 **defer**。安全接入缺口单独记为
交付阻塞：对有明确收益、需要启用的路径应修复并定向复验，不能拿安全缺口作为延期理由，
也不能带已知错误启用。

- **四功能默认启用**：defer——SAW v2 质量已优于 `turbo4k3v`（−24%~−33%），但行宽 528 B > 464 B
  且满口径吞吐/262k 满载未测；BFLA V4 因果正确但仍是有损近似（4K delta +0.034~+0.055）；HachiWare
  V4 快测 512 `saw_hachi` 0.02851 / 4K 0.04167，4K `all4_v4` 0.12891（max 1.18603，诚实记为 opt-in）；
  LeapQuant V5 最温和（0.00870@512 / 0.00497@4096）。各自升默认需同口径门槛分别达标，
  **不因某一臂在单集合内偶然低于参照就改默认**。
- ~~HachiWare / LeapQuant 净显存回收~~：**已完成（v4）**——HachiWare 用 L2 `VmmKvPlane` 2 MiB VMM
  打洞 + INT8 SCB + compact EB 实现真实物理回收（16K 10 层打洞净 KV +28.83 MiB、`all4` 活动显存较
  `none` 省 254.90 MiB）；LeapQuant 用 `Qwen35::recurrent_floats()` 压缩步长实现启动省 134.04 MiB。
  下一步可探索：更激进 rank/EB ratio、跨层联合 SVD、262k 满载打洞收益实测。

## 验证与门禁（本轮）

- `cmake --preset wip-sage` 生成成功（`HERD_FEATURES` 含 `leapquant-v3`）；`build/wip-sage/upstream/strata-poly`
  （md5 `9266348a11e1823f75f458cc9405f8fb`）与 `build/wip-sage/features/turboquant-kv/herd-sage-logits`
  （md5 `40839b8228c5e290c2a3ccb920aaf625`）完整构建。
- **8 个改动的 L2 TU 在 `-fsyntax-only -Wall -Wextra` 下 0 条可执行告警**
  （`vmm_kv_plane.hip` / `saw4.hip` / `attention_overhaul.hip` / `bfla_prefill.hip` / `hachi_attention.hip` /
  `turboquant-kv/seams.cpp` / `gdn_leap.hip` / `leapquant-v3/seams.cpp`；剩余 2 条均为上游
  `runtime.hpp:83` 只读 `nodiscard`）。
- **7 个** GPU 单测全 PASS：`herd.vmm_kv_plane`（2 MiB chunk 精确 map/punch、survivor 逐位、copy/remap/release 零泄漏）/
  `herd.saw4_codec`（gauss 19.31 dB / spiked 20.00 dB / `0x7c00` fail-closed）/
  `herd.bfla_prefill`（因果前缀、有符号针、每头 top-1、非有限 fail-closed、增量==单发、2048 B/块/头预算）/
  `herd.hachi_attention`（rank-256 恒等 SAW4 0.000384 / Turbo4 0.000366、毒化 mid 逐位、net-bytes<raw-mid、图回放）/
  `herd.leapquant_gdn_gpu`（LQV5 41024 B：output rel_l2 0.0010036 / state 0.0019742、NaN 传播、暂存复用）/
  `herd.turbo3_overhaul` / `herd.turbo3_attention`；
  HachiWare M2 host 6/6、LeapQuant 30 层 host 2/2 与全部已构建 host 15/15 亦 PASS。
- `tools/delivery_smoke.sh` PASS；`tools/bench_modules_test.py` **8/8 PASS**
  （`DEFAULT_EXE` 已切至 `build/wip-sage/upstream/strata-poly`，扩展 `env -u` 隔离与
  `saw`/`tq4k3v`/`saw_bfla`/`tq4k3v_bfla`/`tq4k3v_hachi`/`leap`/`all4`/`all4_tq4` 实验臂）。
- `tools/verify_modules.py` **14/18**，与 `git archive HEAD` 纯净归档**完全一致**；
  4 项失败为既有（`build-cap/` 陈旧构建目录、`features/bfla-v2/private` 的
  `native_long_input.hpp` 私有包含、`features/dflash2` 无 HERD_MODULE、`features/hachiware/private/
  qwen35_capture_observer.cpp` 括号），非本轮引入。
- 对抗 CLI seam 计数：`none`/`turboquant-kv`(unset) → 0；`saw4k4v` → 11；`saw4k4v+BFLA` → 12；
  `saw4k4v+HACHI` → 13（含 `copy_seq` + `qwen35_dtor`）；`leapquant-v3`(unset) → 0；
  `leapquant-v3(HERD_LEAP=1)` → 4（含 `recurrent_floats`）；**四合一 → 17（13+4 零冲突）**，
  `strata-poly` 与 `herd-sage-logits` 一致。`HERD_TQ_KV=bogus`、`saw4k4v+HERD_TURBOQUANT_DIAG_Q8=1`、
  `HERD_BFLA=bogus`、`HERD_HACHI=bogus`、`HERD_HACHI_RANK_K=999`、`HERD_LEAP=bogus` 均 SIGABRT(134) fail-closed。
- 运行卫生：RX 6800 显存回归空闲（~102 MB，`101982208 B`），无残留 `strata-poly` 进程，`git -C third_party/upstream status --porcelain` 输出为空。

**V5.2 最终门禁追加（Wave 3+Wave 4+Wave 5，不改 v4/v5.1 历史条目）**：
`build/wip-sage/upstream/strata-poly` md5 `c6a31e15e0a2180b21b275367a9eb3f0`；
`build/wip-sage/features/turboquant-kv/herd-sage-logits` md5 `2bd43b6aa8992c1b37eb53db762332b5`；
8/8 L2 TU `-Wall -Wextra` 0 可执行告警；7/7 GPU 单测 PASS（含 Hachi Pre-RoPE rank-256
`max_err = 0.000383 / 0.000391`、rank-64 `0.001782 / 0.002240`、`auto_route`、严格因果 EB、
`unseal`、VRAM `2048 B/层`、真实 HIP Graph 回放）；`bench_modules_test.py` 8/8；
`delivery_smoke.sh` PASS；`verify_modules.py` 14/18；seam 计数 `0/11/12/14/14/4/18`；
7/7 非法 env SIGABRT (134)；`third_party/upstream` 0 改动；VRAM idle `101,982,208 B`。

## 保留的诚实条款（不得删）

- SAW v2 是 **528 B**，不得报成比现用 464 B 更省；只有明确关掉 TurboQuant 的 Q8 1,088 B
  对照才显小。质量占优（512/4K 均低于 `turbo4k3v`）不等于默认启用，吞吐与 262k 满载未测。
- **两套 prompt 集的 KL 不可跨集合比较**；`0.02791 vs 0.04169` 只在 `/tmp/sage_smoke` 集合内成立。
- BFLA 索引 V4 已在每层仅保留 1 个活跃 32-token 部分子块 FP32 累加器（2 KiB/层），已完成子块
  直写 FP16 均值，成本降至 **2048 B/块/物理头**（4K 1.25 MiB、262k 80 MiB/序列），且保持任意切分
  归约顺序一致；不得再按旧 6144 B/块或「仅 FP16 均值 1.28 MiB」报成本。
- `ROCm 7.17 / clang 24 gfx1030` 会错编嵌套非内联 `__device__`（`__shared__` + 大私有栈帧）；
  新核出现单 lane 结果或 NaN 时先查这条，修法 `__forceinline__`，不得靠降优化级掩盖。
- `ROCm 7.17 / KFD 物理 BO 最小粒度是 2 MiB`（即便 `hipMemGetAllocationGranularity(MINIMUM)` 报 4 KiB），
  `hipMemCreate(64 KiB)` 会 32× 膨胀成 2 MiB BO；VMM 分配须用 `gran_recommended`，
  粒度假设前先实测 `hipMemGetInfo` 实际变化量。
- 历史负结果保留：旧 BFLA 729 µs vs 原生 317 µs 打包缺块慢版、旧 SAW 两核六组全输，
  不被本轮零拷贝/新实现覆盖；它们是不同实现。
- **v4 起 HachiWare / LeapQuant 已实现真实净 VRAM 回收**（不再是 0）：HachiWare 用 2 MiB VMM
  hole-punch 返还未封存不再需要的中段 KV（真机 16K 10 层净 +28.83 MiB、`hipMemGetInfo` 实测上升），
  LeapQuant 用压缩 stride 降 30 层 GDN 状态（`--batch 2` 启动省 134.04 MiB）。仍须如实区分：
  打洞收益随上下文长度增长（4K 小、262k 大），compact stride 收益在启动即固定。
- 冷启动与局部节省均不算提速；对照必须同运行语义。未跑正式单流/双并发满口径，不据此报性能通过。
- **V5 起 HachiWare `unseal_layer` 仅 sink/recent 无损**（`[0, sink)` 与 `[seal_end-recent, seal_end)`
  逐位还原）；丢弃 EB 中段是**有损**近似（零块会污染 softmax 分母），**不得用作回退/复制/持久化恢复**，
  已封存缓存的 rewind 仅允许 `pos==0` 重置或 `0<pos<=sink` 精确 sink 还原，
  `sink<pos<seal_end` 一律 fail-closed `SIGABRT`（`[herd-hachi] fatal`，零 GPU fault、零静默错输出）。
- **V5 的 Turbo 零块须 `norm/scale=0` 才是精确 0.0f**（`norm=1`+index 8 解码为非零 ~0.01/0.02 仍污染分母），
  SAW 零块须双 nibble 均非 `0x8` 且非 `0x7c00` 哨兵；Hachi 打孔须 `can_safely_punch`
  （双头自包含）为真，否则绝不能 punch 中段（另一头会 page fault 读原 KV）。
- **V5 默认 `--graphs ON` 下 VMM 真实回收靠 `Qwen35::head_key` 图键隔离**（`orig*2+sealed`：
  偶=dense 图、奇=sealed 后图，物理互斥防 stale dense 图误读已打孔前缀），
  并在每次图捕获/回放前宿主端 O(1) 检查 2 MiB 前沿（检查行 `+512`、映射至 `pos+n+4096`），
  禁止在图捕获中 `hipMemMap`/同步；物理打孔不再依赖 `graphs=off`，但必须经引擎级 rewind/
  4K+GEN 4300 零 page fault 证明。262k 满载打洞收益仍未实测，不得外推 16K 数据到 262k。
- **V5.2 的 4K `all4` 未过 `≤0.01` 门槛**：扣 row 6 后 `0.04264`（18 行 `0.26623`，扣后 top-1 `17/17`；
  较 V4 `0.12891` 降 66.9%，但较 V5.0 `0.03317` 仍回落）。16K `all4_v52` prefill
  `24.86s` 虽为旧版 `132.45s` 的 5.33× 提速，但仍是 `none` `11.53s` 的 2.16×，**未达生产速度**。
  两条均如实标 opt-in，不作默认。