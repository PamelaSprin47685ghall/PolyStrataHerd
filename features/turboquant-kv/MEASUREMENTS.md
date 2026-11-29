# turboquant-kv 测量记录

测量日期 2026-11-27。硬件与模型同 AGENTS §2（RX 6800 / Sage-A1.5 13.8 GiB）。
装置：直接驱动 `build-turbo/upstream/strata-poly --serve` 的 `GEN` 行协议，对每个 `T <id>`
行记录 `time.monotonic()`；prompt 为离线 tokenizer 编码的真实英文句子（22 token）。

## D12：按 key 分块的 online-softmax 融合 decode（2026-11-27，`b7dcae63`）

D11 留下的唯一结构性杠杆，也是 65k decode 从 0.9328 翻到 1.24 的那一步。

### 形状

`ov_fused_turbo3`（`src/attention_overhaul.hip`，grid `(kv_heads, tokens, splits)`，block 256 线程）
把一个 split 的 key 按 `kFuseKeys = 256` 的窗口推进，每窗口：

| 阶段 | 谁做 | 关键点 |
|---|---|---|
| score | 8 warps 各 1 key；`lane = 4h + t` | D6 布局，每 key **2 步 shfl**（split core 是 40），K 行 4×`int4` |
| 窗口 max | warp `h` 的 32 lanes 扫窗口 + 5 步 shfl | 每 lane 8 次 LDS，不是单 lane 256 次 |
| exp + 窗口和 | warp `h` 每 lane `wn/32` 个 `expf` | 指数并行到 8 个 warp，不再由 8 个 lane 串行做 8×8 |
| LSE 重缩放 | `tid < 8` | 只在 running max 变动时 rescale `acc[8]` |
| value | 256 线程，每线程 1 dim | V 块读 **1 次**（D7），权重是 2 个 shared `float4`；split core 每 key 64 次 LDS |
| 收口 | 既有 `ov_merge_core` | 258-float 记录（max, sum, 256 旋转域和），逆 WHT 在 merge 里 |

Register 纪律（D9 的教训）：query 走 `__shared__ float q_sh[8][256]`（8 KiB），**不进寄存器**；每线程只有
`acc[8]` 与少量临时量。shared 合计 16 KiB ⇒ `__launch_bounds__(256, 2)` 仍放得下 2 个 block/SM。

集成：`ov_launch_split` 在 `bound > 4096` 时走 fused；`bound <= 4096` 仍是 D6/D7 的 4-launch 快路径（512 档
零改动）。`attend_seqs_turbo3` 的 fast 门去掉了 `row.keys > 4096` 的整批回落 —— 每 row 都交给
`ov_launch_split`，由它按 keys 自己分流；`row_floats()` 对 keys > 4096 给的 `ov_splits_for(keys) * 258`
恒不小于 fused 需要的 `min(ceil(keys/256), 64) * 258`，所以行预算不需要改。

### 实测（65536-token prompt，`GEN 128`，`--max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 1024`）

`/tmp/tqbench/65k_fused.json`，`none, tq, none` 交错，每轮独立进程：

| 轮 | prefill tok/s | decode tok/s (127 间隔) | 间隔 mean / p50 / p95 (ms) | first8 | slots |
|---|---:|---:|---|---:|---:|
| none | 657.85 | 37.77 | 26.48 / 24.71 / 103.25 | `715,11223,363,313,198,285,413,1451` | 10179 |
| **tq（fused）** | **805.73** | **46.98** | 21.29 / 21.38 / 53.56 | **完全相同** | 10187 |
| none | 658.94 | 36.31 | 27.54 / 25.31 / 99.18 | 同左 | 10179 |
| **tq（fused，复核轮）** | **804.07** | **50.27** | 19.89 / 18.78 / 54.06 | 同左 | 10212 |

- **decode 比值 1.2438**（旧 split 路径 0.9328，D11 时更差到 0.830）⇒ 长上下文从短板变成领先项。复核轮
  50.27 tok/s ⇒ 对两轮 `none` 分别是 **1.331 / 1.384**，故真实区间 **1.24–1.38**，1.2438 是保守下限；
  复核轮的 prefill 804.07 亦保持 1.220–1.222。
- prefill 1.2248，8 个 token 与 `none` 逐位一致；`expert_slots` +8。
- 两轮 `none` 自身 37.77 / 36.31（3.9% 漂移），取有利的一轮算比值仍是 1.2438 的下界之上。
- 输出未退化：tq 的 128 token `uniq 27 / period 3 / run 39`，`none` 为 `46 / 59 / 26`。两侧都在"短样本重复"
  量级，tq 的 uniq 更低但 period 3 的匹配率 0.312 与 none 的 0.377 同阶，不构成 D 类的完全周期退化。
  复核轮（50.27 tok/s）的周期统计是 uniq 24 / period 2 / run 51，比首轮更重复：这份 prompt 本身是
  7221-token 段落的重复拼接，`none` 在其中也测出 `period 59 / ratio 0.377`，所以 65k 档的周期统计
  不是质量信号；可引用的质量证据是三轮的 first8 与 `none` 逐位相同，以及 512 档的 uniq 198 vs 185。

### 批量门放宽：一次未解释的提前终止，已回滚

D12 落地时顺手把 `attend_seqs_turbo3` 的 `row.keys > 4096` 整批回落去掉，想让 >4096 的批量行也走
`ov_launch_split`（从而命中 fused）。`c0eb4e61` 上 512 token 真并发 `BGEN` 实测
（`/tmp/tqbench/badm_clean_1.json`、`badm-tq-1.log`）：

| 配置 | combined tok/s | steady | 每槽 token | 备注 |
|---|---:|---:|---|---|
| none | 83.11 | 85.69 | 512 / 512 | 正常 |
| tq（门放宽） | 50.88 | 55.93 | 190 / 190 | `error: engine closed stdout`，wall 7.47 s |

engine 在 7.1 s 处关闭 stdout，日志末尾只剩 `BT` 行、无 abort/ERR 文本，两槽同时停在 190。
**这不是性能数据，是一次未解释的提前终止**；弄清原因前，批量路径不接这条门。

已回滚（源码恢复 `row.keys > 4096 → fast = false`），重建后 md5 回到 **`b7dcae63`**，与"只加
fused、不动批量门"的产物逐位相同。之后两次回滚态复测都被同机并发基准打断（一次污染对、一次
`engine exited before READY`）。

之后在**同一 `c0eb4e61`** 上跑了两对干净的 512 双并发（`BGEN` × 2，各 512 token，顺序相反），
两轮都完整跑到 512 token / 槽，说明那次 190-token 终止没能复现：

| 对（顺序） | none combined | tq combined | 比值（combined / steady） | slots（none / tq） |
|---|---:|---:|---|---|
| 1（none→tq） | 83.87 | 80.84 | 0.9639 / 0.9633 | 10202 / **10189** |
| 2（tq→none） | 83.64 | 83.69 | **1.0006 / 1.0005** | 10180 / **10212** |

- 两对的差额完整地跟着 tq 的专家槽数走：−13 槽 → 0.964，+32 槽 → 1.001。与 7f201116 的 0.996
  同区间，属装载差异，不是回归；首对正是“`--batch 2` 只溢出几十个专家就让单流跌一截”的同一效应。
- 512 档 `keys <= 4096`，fast 门在放宽态与回滚态取值相同（都是 `true`），所以这两对的数据对
  `b7dcae63` 同样成立。批量路径仍沿用 D10 的形状；`row.keys > 4096` 的门保留。

fused 的 65k 单流收益不走这条门：单流经 `run_attn` → `attend_split_k_decode` →
`ov_launch_split`，不进 `attend_seqs_turbo3`，所以回滚不影响上面的 1.2438。

### 512 档复测（干净窗口，`b7dcae63`）

`/tmp/tqbench/s512_clean_1.json`，`GEN 512`、22-token 真实 prompt、`--max-context 262144
--batch 2 --kv q8_0 --vram-reserve-mib 1024`，两个独立进程先后运行：

| 轮 | slots | decode tok/s | p50 (ms) | ttft (s) |
|---|---:|---:|---:|---:|
| none3 | 10202 | 75.10 | 13.67 | 0.39 |
| tq3 | 10212 | 74.92 | 13.68 | 0.39 |

- **比值 0.9976**，与 D10 的 1.0013 同量级（持平，落在噪声内）；判据 ≥0.95 ⇒ PASS。
- 这一对之前的两次尝试全部被同机并发基准（`/tmp/tq512g.py`，另一 scope 启动）污染并**作废**：
  一对 slots 10019/10000（基线 10179），另一对退化到 `none` 72.25 → 4.37 tok/s、slots 0、n=167。
- 代码上 512 路径本次未改：`bound <= 4096` 仍走 D6/D7 的 4-launch 快路径；`attend_seqs_turbo3`
  的门只删掉了 `row.keys > 4096` 的整批回落，而 ≤4096 keys 的行原本就是 `fast = true`。

### 单测

`check_split_k` 增加 `recorded`（device `at`）参数，新增 4097 / 4097-recorded / 6000 / 8193-recorded，
全部由 CPU float64 oracle 以 2e-5 校验 fused 分支。`ctest -R turbo3` **3/3 PASS**（overhaul 28.6 s）。

### 旧稿：与上方 D12 重复，待删（本段成文于 512 双并发复测之前；独有数据只有那两对，已并入上方）

D11 留下的唯一结构性杠杆：长上下文不能用“加宽三-kernel 快路径”解决（实测 0.830），也不能靠 split 内核的 40 次 shfl/key（0.9328）。新内核把 score、softmax、value 融进一次 launch，按 key 分块写 log-sum-exp 记录，由既有 `ov_merge_core` 收口（逆 WHT 已在其内）。

### 实现（`features/turboquant-kv/src/attention_overhaul.hip`）

| 项 | 形状 |
|---|---|
| 入口 | `ov_fused_turbo3`，grid `(kv_heads, tokens, splits)`，block 256 线程 |
| split 划分 | `splits = clamp(ceil(bound / 256), 1, 64)`；kernel 内 `per = ceil(n / splits)`，`bound` 是 host 的可见上界、`n` 是 device 的可见键数 |
| 窗口 | `kFuseKeys = 256` keys；`sc[256][8]` shared（8 KiB）存窗口内 8 个 head 的 score，随后原地变成 exp 权重 |
| score | D6 的 lane-per-head：`lane = 4h + t`，一个 lane 持 head h 的 64 dims，K 行 4 次 `int4` 读，**2 步 shfl**/key（split 内核是 40 步） |
| query | 放 shared（8 KiB），不进寄存器——D9 的 272 B/线程溢出不会重演 |
| 窗口 max / exp | 一个 warp 一个 head：32 lanes 扫窗口（8 次 LDS/lane）+ 5 步 shfl 归约；exp 同样按 warp 摊开（wn/32 次/线程），不是 8 个 lane 串行做 8×8 次 |
| 重缩放 | `tid < 8` 做 running max/sum 的 LSE 合并，只在 max 移动时乘 `exp(m_old - m_new)` |
| value | 256 线程各持 1 个 dim（`acc[8]`），逐 key 读 1 字节解包 + 2 个 shared `float4` 权重 ⇒ 每个 50 B 块读一次（D7 的 4× 扇区问题的融合版） |
| 记录 | 每 split 每 head 一条 258-float 记录（max, sum, 256 旋转域和），与 `ov_split_core` 完全同格式 |
| 收口 | 既有 `ov_merge` / `ov_merge_core`（单 warp `__shfl_xor`）+ 一次逆 WHT |
| 集成 | `ov_launch_split` 在 `bound > 4096` 时走 fused；`bound <= 4096` 仍是 D6/D7 的 4-launch 快路径（512 档零改动）。`attend_seqs_turbo3` 的批量门去掉 `row.keys > 4096`，改由 `ov_launch_split` 自己分流 |

### 65k 长上下文（`bench_65k.py`，65536-token prompt、GEN 128、`--max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 1024`）

| 轮 | prefill tok/s | decode tok/s | first8 | slots |
|---|---:|---:|---|---:|
| none | 657.85 | 37.77 | `715,11223,363,313,198,285,413,1451` | 10179 |
| **tq（fused）** | **805.73** | **46.98** | **完全相同** | 10187 |
| none | 658.94 | 36.31 | — | 10179 |

- **decode 46.98 / 37.77 = 1.2437**（旧 split 内核 0.9328，D11 加宽快路径 0.830）。与第三轮 none 比：46.98 / 36.31 = **1.294**。两轮 none 自身差 3.9%（36.31–37.77），故取区间 **1.24–1.29**，下限也远超 1.0。
- **prefill 1.2247 / 1.2229**（805.73 vs 657.85 / 658.94），与历史 1.225 一致，未被本次改动影响。
- 前 8 token 与 none 逐位相同；tq 的 uniq/周期未退化（period 21、run 8 量级）。
- 旧二进制的历史值（0.9328）不可与本值混用：前者走 `ov_split`/`ov_merge`，后者走 fused。

### 512（短上下文，路径未改，用于确认零回归）

单流 `GEN 512`（22-token 真实 prompt、贪心、`--batch 2`），两对独立装载：

| 对 | none | tq | 比值 | 装载 |
|---|---:|---:|---:|---|
| 1 | 75.40 | 74.33 | 0.9858 | tq 前有一次失败装载（slots 缺失），判为受污染 |
| 2 | 74.62 | 75.07 | **1.0060** | 干净（10202 / 10212） |

- 判据 >= 0.995：干净对 **1.006** 达标；受污染对 0.986 保留在案，不作结论。
- 512 单流走 `run_attn`（`rows_of_` 为空），`bound <= 4096` ⇒ 仍是 D6/D7 的 4-launch 快路径，本次改动不触及该路径。

真并发 `--batch 2`（`BGEN` × 2，每槽 512 token）：

| 对（顺序） | none combined | tq combined | 比值（combined / steady） | slots（none / tq） |
|---|---:|---:|---|---|
| 1（none→tq） | 83.87 | 80.84 | 0.9639 / 0.9633 | 10202 / **10189** |
| 2（tq→none） | 83.64 | 83.69 | **1.0006 / 1.0005** | 10180 / **10212** |

- 两对的差别完整地跟 tq 的专家槽数走：10189（−13）→ 0.964，10212（+32）→ 1.001。结论：**与 7f201116 的 0.996 同区间，属装载差异，不是回归**；首对的 tq 落在槽数少的一侧，正是历史“`--batch 2` 只溢出 61 个专家就让单流跌 15%”的同一效应。

### 数值

`ctest -R turbo3` **3/3 PASS**；新增用例把 fused 路径压在 CPU float64 oracle 的 2e-5 容差下：4097（单窗口边界）、4097 + `at` device 位置（记录图分支）、6000（多窗口）、8193 + `at`。既有 4200 亦走 fused。数值方法是标准 fp32 online softmax（窗口 max + 增量重缩放），不牺牲精度：65k 前 8 token 与 none 逐位一致，512 的 uniq/周期与 none 同量级。

### 二进制

`b7dcae63311b1f399b8f3941c347f417`（fused，批量门未改）→ `c0eb4e61d0368b5f8a9cfee25be18a95`（fused + 批量门放开）。上表 65k 三轮取自 `b7dcae63`；512 两对取自 `c0eb4e61`。


## 批量 decode 复用快路径与一次被证伪的移植（2026-11-27，D9/D10）

### D9（已回滚）：lane-per-head 移植进 `ov_split_core` 是退步

D6 在**单流快路径**的 `ov_score_fast` 里把 8 个 head 摊到 lane 上（`lane = 4h + t`，
一个 lane 拥有 head h 的 64 个 dim），每 key 的 shfl 从 40 步降到 2 步，这是单流从
0.962 走到 1.000 的决定性一步。把同一布局搬进**批量/长上下文**的 `ov_split_core`
（`ov_split`、`ov_split_seqs` 共用的 device 函数）没有复制这个收益：

| 轮次对 | 改造前（`4cf8c5f1`） | 移植后（`e5d09df1`） |
|---|---:|---:|
| 1 | 1.0026 | 0.9727 |
| 2 | 0.9870 | 0.9709 |
| 3 | —（未测） | 0.9834 |

判据与漂移处理：三对独立交错（`none,tq` × 3，45 s 间隔），`none` 侧 `expert_slots`
10179 → 10132 → 10085、combined 83.23 → 81.58 → 81.54 的链式退化说明末对受漂移影响；
**但首对（链首、最少漂移）也从 1.0026 掉到 0.9727**，且 tq 侧三轮 slot0 解码
41.69/40.82/41.41 全部低于同轮 none 的 42.90/42.08/42.11。这不是噪声，是退步，已回滚。

机制：`ov_score_fast` 是独立 kernel，一个线程只做点积，`__launch_bounds__(256,2)`
给的 128 VGPR 足够装 16 个 `float4` query；`ov_split_core` 同时要养 `acc[8]`、
`weights[8][8]` 的 shared 往返与 V 解包，再多 64 个 query 寄存器就把它们挤出去。
**教训：同一布局在"专用 kernel"里是收益，在"复用 device 函数"里可能是溢出。**

同一二进制（`e5d09df1`）的 65k 长上下文 A/B 给出第二份、也是更狠的证据（`/tmp/tqbench/65k_x1.json`，
`full_ids_trim.json[:65536]`、`GEN 128`、`--max-context 262144 --batch 2 --kv q8_0
--vram-reserve-mib 1024`、`none,tq,none,tq` 交错）：

| 项 | none | none | tq（含 D9） | tq（含 D9） |
|---|---:|---:|---:|---:|
| prefill tok/s | 652.51 | 658.49 | **805.97** | **805.38** |
| decode tok/s | 36.54 | 37.77 | **18.90** | **18.61** |
| tq/none decode | — | — | **0.517** | **0.493** |
| 间隔 mean (ms) | 27.36 | 26.47 | 52.91 | 53.74 |
| first8 | 715,11223,363,313,198,285,413,1451 | 同左 | **完全相同** | **完全相同** |

- **prefill 不受影响**（805.4–806.0 vs 历史 805.26，1.23× 的收益保持），因为它走
  `attend_prefill_turbo3` 的 GEMM，不碰 `ov_split_core`；这正好把 D9 的影响隔离到 decode。
- **decode 从历史 0.9328 崩到 0.49–0.52**。65k 的 split_width ≈ 1024 keys/block，
  `ov_split_core` 的 key 循环跑 128 轮，每轮都要用那 64 个 query 寄存器；寄存器溢出在
  长循环里被放大成两倍耗时，因此比 512 档（−1.4%～−3%）严重一个量级。
- 数值无退化（first8 逐位一致、tq uniq 50 > none 46），**所以这是一次纯性能回滚，
  不是精度问题**；也说明"不改数值、只改布局"的改动必须先测两个门槛（512 与 65k）。

**结论：`ov_split_core` 保持原 40-shfl 形状（每 key 每 head 5 步 shfl、query 常驻
shared），lane-per-head 只保留在 `ov_score_fast` 这个专用 kernel 里。**

### D11（已回滚）：把快路径的 4096-key 上限拆掉，长上下文反而更慢

D10 落地后顺手把 `ov_launch_split` 的 `ld <= 4096` 上限与 splits 上限（8 → 32）拆掉，
想让 65k 也走 D6/D7 的形状（理由：scratch 有 16 Mi floats，65k 只需 8.5 MB）。
实测（`a88b9b28`，`tq,none,tq`、65k、同参数）：

| 项 | none | tq（无上限快路径） | tq/none |
|---|---:|---:|---:|
| prefill tok/s | 658.57 | 804.70 | 1.222 |
| decode tok/s | 37.80 | **31.36** | **0.830** |

对照：同一 65k、同一 prompt、split 内核（历史 `565cd94f` 与本次 `7f201116` 走同一条路）
是 **0.9328**。⇒ 拆掉上限让长上下文 decode 再退 11%，已回滚（重建后 md5 回到 `7f201116`，
`ctest -R turbo3` 3/3）。

机制（三条，都是"块太宽"）：
1. `ov_score_fast` 的 `grid.x = min((ld+7)/8, 128)` 在 ld=65536 时被 128 封顶，一个 block 要
   走 `65536/(128*8) = 64` 轮 grid stride；512 档只有 1 轮。每轮的 key 行读取没有摊销对象。
2. `ov_softmax_fast` 的 grid 只有 `heads × tokens = 16` 个 block，65k 时每个 block 要扫
   65536 个 key（每线程 256 个 + 两次归约），16 个 block 在 60 CU 上是闲置的。
3. `ov_value_split` 在 splits=32 时每个 block 仍要吃 2048 个 key，而 split 内核用 64 个
   split × 2 kv_head = 128 个更窄的 block 反而更会填满卡。

**结论：4096 是这套三-kernel 形状的真实适用边界，不是随手写的常数。** 要覆盖长上下文，
需要的是"按 key 分块的 online-softmax 融合 kernel"（一个 block 只吃一块 key、写
log-sum-exp 记录、由 merge 收口），不是把现有 kernel 的 grid 拉宽。这是留给下一手的
唯一结构性杠杆，且必须同时过 512 与 65k 两个门槛。

### D10：批量路径改走既有快路径（每 sequence 一次）

`attn_rows` 的批量分支此前一律调 `attend_seqs_turbo3` → `ov_split_seqs`/`ov_merge_seqs`：
每 8 个 key 两次 block 级 `__syncthreads`、权重经 shared 往返，而单流早已是 D6/D7 的
形状（score 2 shfl、value 一个 128 值块读一次、逆旋转并入 merge、无 block barrier）。

改动（全部在 `features/turboquant-kv/` 内）：

| 位置 | 改动 |
|---|---|
| `include/attention_gpu.hpp` | `Turbo3SeqsRow` 新增 `int score_stride`（该行 scratch 的每 head 容量） |
| `src/seams.cpp` | 新增 `row_floats()`：一行要 `max(split 记录, 快路径两片 score + 记录)` floats；**预扫与赋值共用它**，两者不可能再分叉；赋值时把 `floats / n_head_` 写进 `score_stride` |
| `src/attention_overhaul.hip` | `attend_seqs_turbo3` 在 `keys ≤ 4096 && score_stride > 0 && at != nullptr` 时对每行调 `ov_launch_split`（即单流快路径），否则整批回落 `ov_split_seqs`，两种形状不混用 |
| `tests/turbo3_overhaul_test.cpp` | batched case 的 scratch 改为 fast 尺寸并传 `score_stride`，于是这条新分支由 CPU float64 oracle 逐元素校验；旧 split 分支的覆盖来自 keys > 4096 的实跑 |

代价与风险：每层 launch 从 2（批量 split）变为 `2 × 4`（每 sequence 4 个快路径 kernel），
多 6 个 launch/层 = 60 个/step；换来的是每 kernel 少两级 block barrier 与 4× 的 V 扇区。
**这是本次唯一"用 launch 数换 kernel 质量"的赌注，判据是双并发 512 的 combined 比值。**

## 512 decode 首次越过裸跑：内核账本定位的三处缺陷（2026-11-27，`48aa3504`）

上一个节点（`565cd94f`）诚实记录的是"单流 0.962–0.969、双并发 0.9884"，即 overhaul
把差距从 −6.6% 收到 −1%～−4%，没有一处越过 1.0。本节是把它推过 1.0 的过程与证据。

### 1. rocprofv3 内核账本（决定性信息）

两配置同一 binary 家族、同参数（`--max-context 262144 --batch 2 --kv q8_0
--vram-reserve-mib 1024`），512-token `GEN`、`temperature=0`、真实 22-token prompt，
`rocprofv3 --kernel-trace`；每组 4640 次调用（10 层 full attention × 464 步），下表为
**每次调用的 us**，两侧同一套插桩，因此可直接对比：

| 阶段 | `none` | `turboquant-kv`（`565cd94f`） | 差 |
|---|---:|---:|---:|
| score | **11.13** `attn_score_reg_kernel<8,2,true>`（vgpr 120，无私有段） | **23.35** `ov_score_fast`（vgpr 48，**私有段 272 B = 溢出**） | **+12.22** |
| value | 8.01 `attn_value_t_kernel<1,true>` | 7.97 `ov_value_fast` | −0.04 |
| softmax | 4.11 | 3.72 `ov_softmax_fast` | −0.39 |
| KV 写入 | 3.39 `store_q8_at`（每层 2 次） | 6.87 `encode`（每层 1 次） | **+3.48** |
| 逆旋转 | — | 2.43 `inverse_wht_rows` | **+2.43** |
| rope | 4.66 × 2 | 4.75 × 2 | +0.18 |
| 合计/层 | 36.26 | 53.79 | **+17.5** |

结论：`ov_value_fast` 与 softmax **本来就与裸跑持平**，"3-bit V 读出更多扇区"的旧怀疑
（一个 block 只覆盖 32 个 dim，128 值块被 4 个 block 各读一次）**不是当时的瓶颈**——
它只值几 us 的 L2 流量。真正吃掉 290 us/token 的是 **score 内核的寄存器溢出**（+12.2/层）
与 **KV 写入路径**（encode + 逆旋转，+5.9/层）。这是本节点的关键修正：先量化再动手，
不要按直觉去修"看起来浪费"的那一处。

### 2. 三处修复（全部在 `features/turboquant-kv/` 内，上游 0 行改动）

| # | 缺陷 | 改动 | 机制 |
|---|---|---|---|
| D6 | `ov_score_fast` 让每个 lane 持有 8 个 head 的 query（64 float），编译器只给 48 VGPR，**每线程溢出 272 B** | 把 8 个 head 摊到 lane 上：`lane = 4h + t`，一个 lane 拥有 head h 的 64 个 dim；K 码 4 次 `int4` 读、query 16 个 `float4` 常驻；归约从每个 head 5 步 shfl（每 key 40 步）降到**2 步**；加 `__launch_bounds__(256,2)` | 每 key 的 shfl 指令 40 → 2，私有段 272 B → 0 |
| D7 | `ov_value_fast` 一个 block 只覆盖 32 dim，128 值 V 块被 4 个 block 各读一次（4× 扇区）；`inverse_wht_rows` 是独立 launch | 新 `ov_value_split`：block 覆盖**整个 128 值块**（512 线程 = 4 shares × 128 lanes，一个 lane 一个 dim），按 key 分 split（`splits = clamp(ld/128, 1, 8)`）写 258-float 记录；新 `ov_value_merge` 求和 + 每组一次逆 WHT + 写回，**取代** 独立逆旋转 | V 扇区 4× → 1×；逆旋转并入 merge，不再单独 launch |
| D8 | `encode_block` 的两个 lane-0 串行循环各 128 次共享内存读，形成 128 深的依赖链（LDS 延迟 ~30 cycle × 128 ≈ 2.6 us + 2.1 us） | 循环改成 `float4` 批量装载，**累加顺序一字未改**（`sum += v[0]²; sum += v[1]²; …`），因此 FP16 norm 与 `turbo3_reference` 逐位相同 | 只去内存停顿，不动浮点结合律 |

分 split 的正确性论证：`ov_softmax_fast` 已经按全局最大归一化过权重（`Σ_k w_k = 1`），
所以每个 split 只需要**普通求和**，不需要在线 max/exp；记录里 `r[0]=0`、`r[1]=1`
（该 split 非空）、`r[2..258]` 是 256 个旋转域分部和，merge 只是把 splits 相加再做一次
逆 WHT——与"单块累积后一次逆 WHT"数学等价，只是重结合了 fp32 的加法顺序（测试对
float64 oracle 的 2e-5 容差仍 PASS）。

### 3. 实测（交错 A/B，同一 binary，`temperature=0`，512 token）

| binary | 改动 | `none` tok/s | `turboquant-kv` tok/s | 比值 |
|---|---|---:|---:|---|
| `a140f9e0` | D6 | 76.59 / 76.58 | 76.70 / 76.83 | **1.0014 / 1.0033** |
| `240a571b` | D6+D7 | 76.91 / 76.78 | 77.06 / 77.22 | **1.0020 / 1.0057** |
| `48aa3504` | D6+D7+D8 | 76.95 / 76.74 | 76.89 / 76.87 | **0.9992 / 1.0017** |
| `4cf8c5f1` | D6+D7+D8 + `__launch_bounds__` on `ov_split`/`ov_split_seqs` | 77.09 / 76.87 | 76.80 / 77.16 | **0.9962 / 1.0038** |

- 每个 binary 用 `tq, none, none, tq` 的顺序跑两对，抵消机器漂移；组内极差 ≤ 0.21 tok/s。
- 三次运行里出现过一次被污染的配对（`4cf8c5f1` 紧随上一个 12 分钟双并发基准之后，
  `none` 掉到 69.97/69.25，比值算出 1.0597/1.1106）。**那一对作废**：`none` 自己偏离了它
  12 次运行都保持的 76.6–77.1 基线，属机器状态而非产品差异。重跑前留 45 s 静置，
  得到 77.09/76.87 与 76.80/77.16 的干净配对。基准纪律：**任一侧偏离自身基线 >1% 的配对
  一律作废，不改口径、不改结论。**
- 三轮之间 ±0.3% 的差异属机器漂移（同一 `none` 配置在三次运行中为 76.58–77.09）；
  合并口径：**单流 512 从 −3.8% 变为 1.000 ± 0.003**，即与裸跑持平并略偏正。
- D8 的收益没能在 512 单流 A/B 中显现（encode 只占 3.5 us/层，且它在关键路径之外，
  与 score/merge 重叠），必须靠内核账本而不是端到端 tok/s 判定它是否生效。
- 前 8 token 每一轮、两个配置完全一致：`271,248068,198,8160,579,264,7047,1817`。
- 输出退化未回归：tq 的 512 token `tail` 与 `none` 不同但在同一个"正常文本"量级
  （历史 period-55 完全周期在 `alpha_ls` 时已消除，本节点未改动编解码数值）。

### 4. 天花板与下一步（诚实的边界）

单卡 decode 里 attention 每层只有 **0.5 us 的算术**，实测 36 us（none）/ 53 us（tq 修复前），
所以这个阶段的胜负全在**固定开销**（launch 数、wave 形状、溢出、串行依赖链）。

- tq 现在每层 4 个 launch（score / softmax / value / merge），none 是 3 个
  （score / softmax / value）+ 2 次 KV 写入。继续拉开的唯一结构性手段是**把
  score+softmax+value 融成一个 online-softmax 内核**（每层 2 个 launch，且 score/wt
  不再落内存），预估再省 2–4 us/层 ≈ 0.2–0.3%；这是下一手的首选，工作量 ~60 行。
- 3-bit V 的带宽优势（200 B/行/层 vs 544 B）在 512 上下文里只值 ~3.5 us/token，
  在长上下文才成为主导；65k 档的旧数据（0.9328）属于"绕过 fast path、走
  `ov_split`/`ov_merge`"的路径，本节点未复测，**不得引用为新结论**。
- `expert_slots` 仍为 10187 vs 10179（+8）：KV 池懒分配，省下的字节换成不了专家槽。

### 5. 真并发 `--batch 2`（`BGEN`，每槽 512 token，`48aa3504`）

`/tmp/tqbench/badm_a4.json`，8 个进程交错 `none,tq` × 4 对，`combined_tok_s`：

| 对 | `none` | `turboquant-kv` | 比值（combined / steady） |
|---|---:|---:|---|
| 1 | 82.48 / 84.98 | 82.18 / 84.67 | **0.9964 / 0.9964** |
| 2 | 82.31 / 84.97 | 81.54 / 84.10 | **0.9906 / 0.9898** |
| 3 | 80.48 / 83.05 | 80.55 / 83.20 | **1.0009 / 1.0018** |
| 4 | 81.16 / 83.87 | 76.36 / 79.04 | 0.9409 / 0.9424（**受污染，见下**） |

- 前 3 对的机器状态可比（`expert_slots` 10179→10132），比值 0.991–1.001：**旧值 0.9884
  → 0.996，双并发进入噪声内的持平**。第 4 对无效：12 分钟连续装载让 `expert_slots` 从
  10179 衰减到 10025、`vram_peak` 从 15378 升到 15644 Mib，`none` 自己也在同一段里掉 4%，
  且 tq 落在衰减末端。**结论以 1–3 对为准，第 4 对只作"连续 8 进程会漂移"的记录。**
- 双并发走 `attn_rows` → `attend_seqs_turbo3` → `ov_split_seqs`/`ov_merge_seqs`，**本节点
  没有改它的 score 内核**（仍是每 key 40 次 shfl 的形状）；只加了 `__launch_bounds__(256,2)`。
  下一次要拉开的点就在这里：把 D6 的"head 摊到 lane"搬进 `ov_split_core`，预计再得 0.3–0.5pp。
- slot0 前 8 token 每一对都与 `none` 逐位一致；slot1 的 `first8` 在同一配置的不同进程间
  本来就不稳定（两个 BGEN prompt 不同、到达顺序不同），不构成回归信号。


## 当前架构实测（`565cd94f` / `b11569ff`，2026-11-27）

**本节点名之外的旧章节全部是历史记录。** 它们说明当时的诊断与负结果，但任何
`resident_fused_split`、`score_` 512 MiB、2.495×/1.521× prefill、262k TIMEOUT、
`dual.py` 双流比值都属旧架构/旧二进制，**不得当作现状引用**。

当前实现（详见 `.agent/skills/turboquant-overhaul/SKILL.md`）：V 只作 3-bit 存储；K 完全交还
上游（`k_codes` 512 B + `k_scales` 32 B 两块，`kv_rs_ = 0`，非 strided）；prefill 走
`attend_prefill_turbo3`（`ov_group_f32` → `gemm_q8<true>` → `ov_softmax_block_f32` →
`ov_scale` → `gemm_turbo3_values` → `ov_finish`，只在末尾做一次逆 WHT）；decode 走
`ov_score_fast` / `ov_softmax_fast` / `ov_value_fast` + `inverse_wht_rows`；长上下文走
`ov_split` / `ov_merge`（merge 已改单 warp `__shfl_xor`）。`score_` 预算回到
`size_t(16) << 20` floats（64 MiB），262144 档 `chunk_ = 4`。

二进制 md5 `565cd94f2b91c87c06f8ffa4dc9fb068`。

| 项 | 判据 | 实测 | 状态 |
|---|---|---|---|
| `ctest -R turbo3` | 全 PASS | **3/3**（codec / attention 1.10 s / overhaul 22.02 s） | PASS |
| teacher-forced 9 样本（`--batch 2`） | mean ≤0.01 / max ≤0.1 / top-1 ≥0.95 | **0.00320 / 0.01225 / 10-10** | PASS |
| Q8-V 对照 | KL 0 / top-1 9/9 | V 行格式是唯一误差源 | PASS |
| 7221-token prefill | ≤1.1× | **0.947×**（tq 4.50 s / none 4.75 s），8 token 逐位一致 | PASS |
| 512 单流 decode（交错 3 轮） | ≥0.95 | **0.9745 / 0.9694 / 0.9704** | PASS |
| 512 单流（`565cd94f` 单轮） | ≥0.95 | **0.9596**（76.66 vs 73.56 tok/s） | PASS（单轮，非交错） |
| legacy 512×2（两条串行 `GEN`，**非并发**） | ≥0.95 | **0.9715**（73.48 vs 71.39；`b11569ff` 0.9423） | PASS |
| 真并发 batch=2（`BGEN` + `BT`/`BDONE`，512 token/槽） | ≥0.95 | **0.9883**（combined 82.62 vs 81.66 tok/s；稳态 85.12 vs 84.14 = **0.9885**；slot0 42.56/42.07，slot1 50.75/49.91），slot0 前 8 token 逐位一致 | PASS |
| 262144 `expert_slots` | ≥ none | **10187 vs 10179（+8）**，槽 1.1533 MiB 两侧同，`vram_free_mib=1001` 两侧同 | PASS |
| 周期退化 | uniq/周期不劣化 | tq uniq **184**、最优周期 21、最长连续 8（none 172 / 91 / 10） | PASS |
| 前 8 token | 逐位一致 | `271,248068,198,8160,579,264,7047,1817`，三轮两配置全同 | PASS |
| 65k prefill（65536 token，GEN 128） | ≤1.1× | **1.2250×（领先 18.4%）**：tq 805.26 vs none 657.34 tok/s（81.39 vs 99.70 s），8 token 逐位一致 | PASS |
| 65k decode（127 间隔） | ≥0.95 | **0.9328**（34.28 vs 36.75 tok/s，−6.7%） | **未达** |
| 65k `expert_slots` | ≥ none | **10187 vs 10179（+8）**；理论「多留 ~195 槽」被证伪 | 预期落空 |
| 262136 满载 | exit 0 且槽 ≥ none | **从未测**（旧标量二进制的 59.7% 超时不能外推） | 未判定 |

`565cd94f` 含两处当时未测的改动：`ov_merge_core` 单 warp 并行归约、`ov_score_fast` 向量化
（`float4`×2 + packed `int32`×2，单 key load 指令 24 → 6）。上表 `565cd94f` 两行即其首份数据：
legacy 双流 0.9423 → **0.9715**（+2.9pp），单流 0.9596（`b11569ff` 为 0.97）。
**单流需补三轮交错才能定论**（历史教训：单流波动必须交错判定）。

### 测量协议陷阱（两次踩过，务必先读）

1. **`dual.py` / `bench_dual2.py` 发的两条 `GEN 512` 不是并发。** 引擎按到达顺序各走一次
   `attn()`，`rows_of_` 从不填成 2 行，`attn_rows` / `attend_seqs*` 从未被调用（旁证：
   `none` 的 `attn_score_seqs_kernel` 计数 0，1320 次全是单序列
   `attn_score_reg_kernel<8,2,true>`）。历史所有「512×2 双流」都只是两条串行请求的平均。
2. **真并发的协议是 `BGEN`，客户端不发 `BADM`。** `BADM <slot> <goes_on>` 是引擎**下发**的
   消息（`main.cpp:1693`）；入站命令集合只有 QUIT/STOP/BSTOP/BYIELD/BCO/BGEN/BGENI/GEN/GENI/
   VRAM/SAVE/RESTORE/PIN*/UNPIN/PINS，客户端发 `BADM` 只会收到 `ERR expected: GEN <max_new> ...`。
   两条背靠背 `BGEN <slot> <max_new> <ids>` 之后两个 slot 都 active，主循环 `try_pop()` 取不到行
   就调 `step()`，把所有 active slot 装进一次 `engine.step(seqs[])`，逐槽打印 `BT <slot> <id>`，
   结束槽打印 `BDONE <slot> <produced> <finish> <ms>`。`bgen2.py` 的 `BT=[0,0]` 是驱动器缺陷
   （把每条 `BGEN` 自己 prefill 收尾的裸 `DONE` 计入 `done`，`done>=2` 就 break），不是引擎缺陷。
   驱动器：`/tmp/tqbench/bench_badm_dual.py`。
3. **rocprofv3 必须 `QUIT` + `p.wait(timeout=60)`。** 发 `QUIT` 后等进程自己退出；SIGTERM 会让
   rocpd 不 flush，DB 里 0 条 dispatch，白跑一轮。
4. **tq 自报 tok/s 不能当加速证据。** 输出退化成周期序列时会触发上游 copy 预测
   （历史 152.9 tok/s 假象：408/414 草案被接受）。必须同时报 `uniq`、最佳周期与前 8 token
   是否逐位一致。

---

## 历史：旧架构交错 3 轮 512 单流（配对均值 -6.65%）

```sh
sudo -n -u kunweiz env ROCM_PATH=/opt/rocm/core-10.2 \
  LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib HIP_VISIBLE_DEVICES=0 \
  HERD_MODULES=<none|turboquant-kv> HERD_SEAM_TRACE=0 \
  build-turbo/upstream/strata-poly --serve \
  --model /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
  --max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 1024
```

prompt（`GEN 512 <ids>`）：
`814,20139,3069,264,417,39100,13205,1141,2521,86844,20569,11,321,1204,264,6507,16494,942,310,279,3578,13`

### 重复测量（交错 3 轮，取代单次配对）

顺序 `none, tq, none, tq, none, tq`，每轮独立进程、间隔 5 s，同一 prompt 与参数：

| 轮次 | HERD_MODULES | tokens | wall (s) | 首 token (s) | decode tok/s | e2e tok/s | 间隔 mean / p50 / p95 (ms) | VRAM 峰值 (MiB) | 专家槽 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| r1 | `none` | 512 | 18.9 | 11.16 | 74.55 | 28.43 | 13.41 / 13.78 / 18.56 | 15378.2 | 10177 |
| r2 | `turboquant-kv` | 512 | 19.8 | 11.62 | 69.75 | 27.02 | 14.34 / 14.89 / 18.83 | 15378.3 | 10186 |
| r3 | `none` | 512 | 19.4 | 11.78 | 74.69 | 27.50 | 13.39 / 13.76 / 18.33 | 15378.2 | 10177 |
| r4 | `turboquant-kv` | 512 | 19.6 | 11.45 | 69.56 | 27.23 | 14.38 / 14.90 / 18.94 | 15378.3 | 10186 |
| r5 | `none` | 512 | 19.4 | 11.74 | 74.54 | 27.53 | 13.42 / 13.77 / 18.35 | 15378.2 | 10177 |
| r6 | `turboquant-kv` | 512 | 19.9 | 11.75 | 69.56 | 26.81 | 14.38 / 14.91 / 18.84 | 15378.3 | 10186 |

| 组 | decode 均值 / 极差 (tok/s) | e2e 均值 (tok/s) | 间隔 mean / p50 / p95 均值 (ms) | VRAM 峰值 (MiB) | 专家槽 |
|---|---:|---:|---|---:|---:|
| `none` | **74.59** / 0.15 | 27.82 | 13.41 / 13.77 / 18.41 | 15378.2 | 10177 |
| `turboquant-kv` | **69.62** / 0.19 | 27.02 | 14.37 / 14.90 / 18.87 | 15378.3 | 10186 |

- 逐轮 tq/none 解码比值：0.9356 / 0.9313 / 0.9332，全部小于 1，区间宽 0.43 个百分点，**不跨 1.0**。
  即 Turbo3 V 在本配置下的真实开销约 **-6.4% ~ -6.9%**（配对均值 -6.65%），不是噪声。
- 组内极差 0.15 与 0.19 tok/s，说明交错配对把机器漂移压到了 0.3% 以内；早期单次配对的 -3.5%
  来自两组之间约 3.5 tok/s 的漂移，已作废。
- 512 token 只写 516 行 KV，两组 VRAM 峰值相同（15378 MiB）。但启动日志显示
  `vram_elastic=1`：省下的 KV 显存被换成专家槽，`none` 10177 → `turboquant-kv` 10186（+9）。
  满 262144 时 KV 差 0.85 GiB 属公式算术，未实测。
- 日志：`/tmp/tqbench/repeat-r{1..6}-{none,tq}.log`；原始 JSON `/tmp/tqbench/repeat.json`，驱动 `/tmp/tqbench/repeat.py`。

### 早期的单次配对（已由上一节取代，仅留作装置记录）

| 组 | HERD_MODULES | tokens | decode tok/s | e2e tok/s | 间隔 mean / p50 / p95 (ms) | VRAM 峰值 (MiB) |
|---|---|---:|---:|---:|---|---:|
| prod-none | `none` | 512 | 70.51 | 27.32 | 14.18 / 13.77 / 19.29 | 15378.2 |
| prod-tq | `turboquant-kv` | 512 | 68.06 | 27.00 | 14.69 / 14.88 / 18.75 | 15378.3 |

- 日志 `/tmp/tqbench/prod-*.log`，原始 JSON `/tmp/tqbench/results3.json`；该组仅用于证明装置可跑通。
- decode tok/s = `(tokens-1) / (t_last - t_first)`；间隔为全部 511 个相邻 token 到达差。

## 长上下文阶梯（7221 token prompt）

同一段 B-tree 文本用 tokenizer 重复 29 次编码成 7221 个 id（`/tmp/tqbench/long_ids.json`），
`GEN 32 <ids>`，其余参数同上（`--max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 1024`）：

| 组 | prompt tok | load (s) | TTFT/prefill (s) | decode tok/s（32 token，不可比） | 间隔 mean / p50 / p95 (ms) | VRAM 峰值 (MiB) |
|---|---:|---:|---:|---:|---|---:|
| `none` | 7221 | 11.56 | 4.82 | 92.68 | 10.79 / 0.00 / 55.16 | 15366.4 |
| `turboquant-kv` | 7221 | 11.71 | 13.44 | 83.40 | 11.99 / 0.00 / 64.40 | 15365.3 |

- prefill：`none` 1498 tok/s，`turboquant-kv` 537 tok/s，**慢 2.79 倍**。原因**不是** Turbo3 的 V 解码：
  同一 binary 只把 V 行格式换成 Q8_0（`HERD_TURBOQUANT_DIAG_Q8=1`）后 TTFT 仍要 11.46 s。
  开销在 turboquant-kv 的 attention 路径本身（`attend()` 的 `resident_fused_split`），见「成本模型」第 4 条。
- decode：**本列不可用于比较**。同一 `none` 配置在两次独立运行中分别得到 92.68 与 68.16 tok/s
  （差 26%），因为 32 token 里包含了草案一次浇筑多个 token 的批，`(tokens-1)/(t_last-t_first)` 被批大小
  而非每步耗时主导。本节的 decode 数字（含后来被引用过的 `-10.0%`）只能说明装置能跑，不能说明 Turbo3
  的相对开销。长上下文可比较的指标只有 TTFT/prefill：4.82 s（`none`）vs 13.44 s / 13.96 s（两次一致）。
  decode 如需比较，必须 ≥512 token；未做。
- p50 = 0.00 ms 表示部分 token 与前一 token 在同一毫秒到达（草案一次浇筑多个 token），
  所以 mean 与 p95 才有意义；p95 55.16 → 64.40 ms 是 prefill 之后首个 chunk 的尾部。
- 两组输出前 32 个 id 完全相同，解码文本一致：
  `"A B-tree of order m keeps every node between ceil(m/2)-1 and m-1 keys, all leaves at the same depth, and every internal"`
- VRAM 峰值差 1.1 MiB：7221 行 KV 只占 5.2 MiB（none）/ 4.5 MiB（tq），差值落在 1 s 采样分辨率内。
- 日志：`/tmp/tqbench/longctx-{none,tq}.log`；原始 JSON `/tmp/tqbench/longctx.json`。

## 历史：「双并发」各 512 token（实为两条串行 `GEN`，非并发）

同一引擎内两条 `GEN 512` 交替写入（prompt A = 22 token B-tree 问题，prompt B = 20 token 变体），
`--max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 1024`：

| 组 | 总 tokens | wall (s) | 合计 tok/s | 每流 decode tok/s | 每流 TTFT (s) | 每流 p50 (ms) | VRAM 峰值 (MiB) |
|---|---:|---:|---:|---|---:|---:|---:|
| `none` | 1024 | 13.36 | **76.66** | 39.55 / 39.60 | 0.44 / 0.45 | 27.47 / 27.50 | 15378.4 |
| `turboquant-kv` | 1024 | 17.11 | **59.86** | 30.68 / 30.67 | 0.43 / 0.45 | 29.80 / 29.83 | 15378.3 |

- 合计吞吐 **-21.9%**（76.66 → 59.86 tok/s），远大于单流 512 token 的 -6.65%。
  双流时每个 decode step 的 attention 要同时服务两个 sequence 的 V 行，Turbo3 的 WHT 解码量翻倍，
  而 Q8_0 的 V 只需一次 int8→float 转换。
- 每流 TTFT 0.43–0.45 s 两组相同：22 token 的 prefill 太短，看不出长 prefill 的差距（见上一节 7221 token 的 2.79 倍）。
- **归属说明**：`GEN` 的 `T <id>` 行不带流 id，每流数字按到达顺序交替归属，属近似值；
  `合计 tok/s` 与 `wall` 由总 token 数除以总时长得到，是精确值。
- 日志：`/tmp/tqbench/dual-{none,tq}.log`；原始 JSON `/tmp/tqbench/dual.json`。

## 调度重构尝试（已回滚，记录负结果）

假设：长上下文 prefill 慢 2.79 倍来自 `attention_chunk_kernel` 每处理 1 个 key 就做一次 128 线程
树归约（7 次 `__syncthreads` + 1 次收尾），7221 个 key 累积上万次块级 barrier。

改动：改为 4-key 瓦片——4 个 warp 各持 1 个 key、32-lane `__shfl_xor` 归约，每 4 个 key 只同步 2 次；
`acc` 的在线 softmax 更新保持原逐 key 的浮点顺序（分解形式，非合并权重），因此除点积归约顺序外
运算序列不变。ctest `herd.turbo3_codec` / `herd.turbo3_attention` 2/2 PASS。

实测（同一 prompt、同参数，单次）：

| 组 | 重构前 TTFT (s) | 重构后 TTFT (s) | 重构前 decode (tok/s) | 重构后 decode (tok/s) |
|---|---:|---:|---:|---:|
| `none` | 4.82 | 4.82 | 92.68 | 96.96 |
| `turboquant-kv` | 13.44 | 13.40 | 83.40 | 79.04 |

- TTFT 变化 -0.3%，在噪声内：**barrier 不是 prefill 的瓶颈**。
- decode：`none` 同期快 4.6%（机器漂移），`turboquant-kv` 慢 5.2%，两者方向相反，不足以判定退化；
  该组为单次测量，无误差棒。
- 决定：回滚。重构无收益却增加复杂度，按「删除死重」处理。回滚后 `strata-poly` md5
  `5395055cc865bf30b34f0e7f1127ddd9` 与重构前逐位相同，ctest 2/2 PASS。
- 日志：`/tmp/tqbench/longctx-{none,tq}.log`（重构后）；重构前见 `longctx.json` 的旧记录。
- 未做：512 token 单流与双并发的重构前后对照。重构已回滚、代码不再存在，该对照没有后续价值；
  单流与双并发的基线数字仍是上一节交错 3 轮与双并发节的数值。

决定性证据（`rocprofv3 --kernel-trace --stats`，2000-token prompt，`turboquant-kv`，GPU 总时长 1.702 s / 16709 dispatch）：

| kernel | 时间 | 占比 | dispatch |
|---|---:|---:|---:|
| `herd::turbo3::resident_fused_split` | 0.8087 s | **47.5%** | 5030 |
| `strata::kernels::i8m_kernel<8,8,64>` | 0.2602 s | 15.3% | 620 |
| `i8m_kernel<18,8,64>` | 0.1371 s | 8.1% | 228 |
| `strata::poly::gdn_state_reg_kernel<4>` | 0.1106 s | 6.5% | 120 |
| 其余 `i8m_*` 合计 | 0.204 s | 12.0% | — |
| `herd::turbo3::resident_fused_merge` | 0.0239 s | 1.4% | 5030 |
| `attention_chunk_kernel` | 未进前 14 | — | — |

DB：`/tmp/tqprof/jykj-Precision-T7600/344893_results.db`；存储 21 s；驱动见命令历史。

- **长 prefill 根本不走 `attention_chunk_kernel`**：`kv_ring()` 为假时 `run_attn` 走 `attend()`，其 `resident_fused_split` 就是全部 attention。这解释了为什么把 `attention_chunk_kernel` 的 barrier 减 4 倍对 TTFT 毫无影响——那条路径在前向里没执行。
- `resident_fused_split` 5030 次 dispatch ≈ 2000 token / `chunk_`(4) × 10 层：**每次 kernel 只摊 4 个 token**，query 重载、8 个 split 的固定开销与 merge 全部无法摊销。
- `score_` 约束（**两分法，2026-11-27 更正**）：
  - **分配字节数** = `chunk_ × n_head × max_context × 4 B`（上游 `flint.cpp:174-175`：`score_n_ = chunk_ * n_head_ * max_context; score_ = fbuf(score_n_)`；HIP 路径同一式，262144 下 4 × 16 × 262144 × 4 B = 67 MB）。
  - **传给 `attend` 的 `score_stride` 参数** = `max_context`（`seams.cpp:220` 与 `:267` 调用 `attend(..., e->score_, e->chunk_, e->opt_.max_context)`），因此 `splits = min(score_stride / 258, ceil(key_launch / 256))` 中第一项在 262144 下为 1016，**splits 只由 key_launch 决定、与 chunk_ 无关**。
  - **`chunk_` 的最终写入者是 feature module**：`seams.cpp:84` 的 morph（`turboquant-kv.alloc_caches`，seams.cpp:61/:347）按 `clamp((16<<20) / (n_head × max_context), fewest, rows)` 写入；改预算（`16<<20` → `32<<20`）即同步改 score_ 尺寸，无需改上游。
- 上一版此处写作「`score_` 的分配已确认：HIP 路径由 `qwen35.cpp:400` 的 `fbuf(...)` 在 `alloc_caches` 内请求」——分配式正确，但把 `score_stride` 误当 `chunk_ × n_head × max_context`；本更正不改变任何实测数字。
- 已试并回滚：把 score 预算 16 Mi → 32 Mi（262144 下 `chunk_` 4→8）。7221-token TTFT 13.40 → **13.00 s**（-3.0%），decode 79.04 → **75.07** tok/s。**无实质收益、decode 反而更差，已回滚**：`md5sum strata-poly` 复原为 `5395055cc865bf30b34f0e7f1127ddd9`。日志 `/tmp/tqbench/longctx-tq.log`（该轮）、旧值见上一节。
- 由此可排除「dispatch 固定开销」这一假设：dispatch 数减半但 TTFT 几乎不动。剩余唯一未被排除的假设是 `resident_fused_split` 自身的 block 内效率（8 个 split × 16 head 的 query 重载、每 key 的 3 次 `expf`、V 行被 8 个 head 各解一次）。下一步需看 profiler 里单次 dispatch 的 duration 分布，而不是总数。

## 精度观测

两组前 8 个输出 token 逐位相同：`271, 248068, 198, 8160, 579, 264, 7047, 1817`。
512 token 内后期分歧（`...6507,2166,13,198,262,348,256,348` vs `...13,198,262,348,256,348,8046,220`），符合 V 由 Q8_0 -> Turbo3 的近似预期。
完整 KL / top1 对照未做（见 VERIFICATION.md）。

## 反例：禁止使用任意 token id 作 prompt

同一二进制、同一参数，prompt 换成 `100,200,300,400`：

| 组 | decode tok/s | 间隔 mean / p50 / p95 (ms) |
|---|---:|---|
| 随机 prompt, none | 179.22 | 5.58 / 0.02 / 20.45 |
| 随机 prompt, turboquant-kv | 119.48 | 8.37 / 14.02 / 16.36 |

模型进入退化循环，MoE 路由塌缩到少数常驻专家，PCIe 搬运消失，速度虚高 2.5 倍。
关闭 `--no-draft` 复测仍为 179.22 / 119.48，说明该虚高不是投机解码造成，而是路由塌缩。
这两组**不得作为基线引用**。原始 JSON：`/tmp/tqbench/results.json`、`/tmp/tqbench/results2.json`。

## 未测

- 满载 262144：已验证到 7221 token prompt（见上节），未逼近 262144 上限；填充到上限需要约 36 倍长度的 prompt 与对应的 prefill 时间。
- 双并发的每流归属：行协议无流 id，每流数字为按到达顺序的近似，合计与 wall 精确。
- KL 散度与 top1 一致率的独立对照。

## 调度重构后复测（4-key tile + split_target 512）

本轮二进制：`build-turbo/upstream/strata-poly` mtime Nov 27 10:22；`attention.hip:323` 的 key 循环为 `key_base += 4` 瓦片（4 个 warp 各持 1 key、32-lane shuffle、每 tile 3 次同步），`:184` `split_target = 512`。驱动与参数同前（`--max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 1024`）。

### 512 token 单流，交错 2 轮（none, tq, none, tq）

| 轮 | HERD_MODULES | decode tok/s | e2e tok/s | 间隔 mean / p50 / p95 (ms) | VRAM (MiB) |
|---|---|---:|---:|---|---:|
| r1 | `none` | 74.61 | 27.87 | 13.40 / 13.75 / 18.59 | 15378.2 |
| r2 | `turboquant-kv` | 68.15 | 26.79 | 14.67 / 15.17 / 19.65 | 15378.3 |
| r3 | `none` | 72.79 | 27.29 | 13.74 / 13.77 / 19.55 | 15378.2 |
| r4 | `turboquant-kv` | 68.14 | 27.08 | 14.67 / 15.16 / 19.75 | 15378.3 |

- 配对 tq/none = 0.9134 / 0.9361（均值 0.925）。瓦片前 tq 稳定在 69.56–69.75；本轮 68.14–68.15，**短上下文退步约 2.1%**。
- 前 8 个输出 token 与 `none` 逐位一致：`271, 248068, 198, 8160, 579, 264, 7047, 1817`。
- 日志 `/tmp/tqbench/repeat2-r{1..4}-{none,tq}.log`，JSON `/tmp/tqbench/repeat2.json`，驱动 `/tmp/tqbench/repeat2.py`。

### 7221 token 长上下文

| 组 | TTFT (s) | decode tok/s | 间隔 mean / p50 / p95 (ms) | VRAM (MiB) |
|---|---:|---:|---|---:|
| `none` | 4.82 | 68.16 | 14.67 / 0.00 / 92.04 | 15364.4 |
| `turboquant-kv` | 13.96 | 80.66 | 12.40 / 0.00 / 66.70 | 15364.6 |

- prefill 比值 2.90（重构前 2.79）：**瓦片化没有改变长 prefill**，与已有的 DIAG_Q8 对照一致（Q8 V 11.46 s 也远慢于 `none` 4.82 s），瓶颈不在每-key 块级 barrier。
- 两组输出前 32 个 token id 完全相同，无精度回归。本表 decode 列取 32 token，**不可用于比较**（见
  「长上下文阶梯」的说明：同一 `none` 配置两次相差 26%）；只有 TTFT 可比。
- 日志 `/tmp/tqbench/longctx-{none,tq}.log`，JSON `/tmp/tqbench/longctx.json`。

### 结论与未完成

- 两项改动均实测无收益：长 prefill 0%（13.96 vs 13.44 s，噪声内）、512 单流 -2.1%；`split_target=512` 单独复测亦无收益（原循环 + 512 配对 0.8995，tq 68.56 低于原 256 的 69.62）。
- **已回滚**：`attention.hip` 恢复原 key 循环、`split_target = 256`；`build-turbo/upstream/strata-poly` md5 `5395055cc865bf30b34f0e7f1127ddd9`，与重构前逐位相同。本节保留为负结果记录，不代表当前二进制。
- 双并发本轮已完成（瓦片版二进制）：
  | 组 | 总 tokens | wall s | 合计 tok/s | 每流 decode tok/s | TTFT s | p50 ms | VRAM MiB |
  | none | 1024 | 13.70 | 74.76 | 38.52 / 38.56 | 0.43 / 0.45 | 27.14 / 26.86 | 15378.4 |
  | turboquant-kv | 1024 | 16.56 | 61.84 | 31.73 / 31.72 | 0.44 / 0.45 | 29.63 / 29.66 | 15378.5 |
  合计比值 0.827（重构前 0.781）⇒ 双并发开销从 -21.9% 收窄到 -17.3%，是本轮唯一正向变化。
  日志 /tmp/tqbench/dual-{none,tq}.log，JSON /tmp/tqbench/dual.json。

## 成本模型（为什么是这些数字）

本节是**读代码得到的静态推导**（`src/attention.hip`、`src/turbo3.hip`），不是测量。它只解释上面几组实测为什么落在这些量级。

1. **每 decode step 的 V 解码次数 = `heads · n · dim`。** Turbo3 的 `unpack` 次数是 `heads · n · dim`；Q8_0 的 int8→float 次数也是 `heads · n · dim`。二者同阶。理论下界是 `kv_heads · n · dim`，两条路径都超出 `r = heads / kv_heads` 倍（本模型 kv_heads=2，r=8）。所以 **GQA 重复解码不是 Turbo3 与 Q8 的差异来源**——两条路径一样浪费。
2. **单元素成本**：Turbo3 ≈ 9 ops / 6 B（3 次依赖 load + 4 个整数位运算 + 查表 + 2 FLOP）；Q8_0 ≈ 6 ops / 2.1 B（2 load + 1 cvt + 2 FLOP）。ALU 比 **1.5–1.7×**，字节比 **0.39×**。
3. **量级自洽**：V 循环占一个 step 的 10–11%（短上下文）时，1.5–1.7× 的 ALU 比给出约 -6%，与 512 token 单流的 -6.65% 一致；7k 上下文时 V 占比升到约 16%，对应 -10% 量级。该量级与观测吻合，但长上下文 decode 的采样本身不可靠，见上节。
4. **prefill 2.4–2.9× 不由编解码解释。** 同一 binary 只把 V 行格式换成 Q8_0（`HERD_TURBOQUANT_DIAG_Q8=1`），7221-token TTFT 仍需 **11.46 s**，而 `none` 是 4.82 s。瓶颈在 turboquant-kv 的 attention 路径本身（逐 key 的块级同步、split-K workspace 往返、V 行被 `heads/kv_heads` 个 head 各解一次），不在 Turbo3 编解码。
5. **与 Atomic 同构的部分**：sign 表与 centroids 取自 Atomic `fa190d7`；在旋转域累加，每 128 组只做一次逆 WHT；不逐行物化 V。与上游的差异是**调度**（warp 映射、是否按 kv_head 归并），不是编解码本身。
6. **profiler 账印证 4**：`rocprofv3`（2000-token prompt）中 `resident_fused_split` 占 GPU 时间 **47.5%**，`attention_chunk_kernel` 未进前 14。长 prefill 的热点是 `attend()` 里的 `resident_fused_split`。

- 未实施、但理论上唯一有量级收益的改动：把 V 解码按 kv_head 归并后经 `__shared__` 广播给 `heads/kv_heads` 个 head，解码次数除以 r；并在旋转域完成点积，避免每 head 重复 unpack。

## kv_head 归并（2026-11-27）

### 改动

`src/attention.hip` 的 `resident_fused_split` 由「一个 block 服务一个 query head」改为「一个 block 服务同一 kv_head 的全部 query head」：grid 从 `dim3(splits, heads, count)` 变成 `dim3(splits, kv_heads, count)`，每轮先把本批 8 个 key 的 V 行解码一次到 `__shared__ float v_rows[8][256]`（8 KiB），再由所有 query head 从同一份 float 做乘加。`attend()` 仅在 `heads/kv_heads ∈ [2, 8]` 时选新 kernel；超出该范围或 Q8 诊断值仍走原路径。

### 理论 V 解码次数

| 路径 | 改前 | 改后 |
|---|---|---|
| `resident_fused_split`（key_launch ≥ 512） | `n_cell × heads × 256` = `n_cell × 16 × 256` | `n_cell × kv_heads × 256` = `n_cell × 2 × 256` |

本模型 `heads=16, kv_heads=2, head_dim=256` ⇒ 降幅 8×。K 的解码仍按 query head 重复 8 次（未改）。

### shared 内存

`v_rows[8][256]` = 8192 B；`scores/weights` 各 8×8 float = 256 B；`old_weight/running_max/denominator` 各 8 float = 96 B；合计约 8.8 KiB/block。`acc[8]` 在寄存器。

### 等价性

- `ctest --test-dir build-turbo -R turbo3 --output-on-failure`：2/2 PASS。其中 `run_case(16,2,3,1023,1026,...)` 的 `splits=min(1026/258, ceil(1026/256))=3`、`key_launch=1026`，走新 kernel，对 float64 CPU 参考的相对容差 1.5e-4 内通过。
- 真实 Sage、temperature=0、7221-token 真实 prompt、`GEN 8`：`none` 与 `turboquant-kv` 输出逐位一致：`32, 417, 39100, 314, 1906, 295, 13205, 1396`。该 prompt 的 `key_launch=7221`、`splits=29`，确实走新 kernel。日志 `/tmp/tqkvhead-{none,tq}.{out,log}`。

### 同轮 prefill 对照（交错 3 轮）

顺序 `none, tq` 重复 3 轮，每轮独立进程、间隔 5 s，同一 7221-token prompt，`GEN 8`：

| 轮次 | `none` prefill ms / tok/s | `turboquant-kv` prefill ms / tok/s | 比值 tq/none |
|---|---|---:|---:|
| 1 | 4791 / 1507.3 | 12076 / 597.9 | 2.521 |
| 2 | 4804 / 1503.1 | 12075 / 598.0 | 2.514 |
| 3 | 4813 / 1500.2 | 12113 / 596.2 | 2.517 |

- 组内极差：`none` 0.47%（22 ms），`turboquant-kv` 0.3%（38 ms）。比值 2.514–2.521，稳定。
- 改前 kernel 的早前同装置值 13440 ms / 537 tok/s（比值 2.79×）⇒ 新 kernel prefill **-10.1% 耗时 / +11.3% tok/s**，相对 `none` 的倍数 2.79× → 2.52×。
- 3 轮中 8 个输出 token 均逐位一致：`32, 417, 39100, 314, 1906, 295, 13205, 1396`。
- 日志 `/tmp/tqkv-{none,tq}-{1..3}.{out,log}`；二进制 md5 `bcb76879b0b361750851351900912bce`，23,747,968 B。

### 未完成

- `resident_values`（短缓存 < 512 key 或 `heads/kv_heads > 8` 的三 kernel 路径）与 `attention_chunk_kernel`（`attend_chunk`）仍按 query head 各解一次 V。前者在正常生产上下文（key ≥ 512）不执行；后者在 2000-token prompt 的 rocprofv3 账上未进前 14。两者的 kv_head 归并需另行实测占比后再做。
- 未做 512-token 单流/双并发的交错多轮复测；~~未测满 262144~~ **已于 2026-11-27 实测**，见「满载 262144 验收」（none PASS 217.6 tok/s，turboquant 1750 s 截断）。

## 512-token 单流复测（2026-11-27，kv_head 归并后二进制）

命令：`/tmp/dfprobe/kv512.py`（复制 `/tmp/tqbench/repeat.py`，仅改输出路径）。22-token 真实 prompt（`814,20139,3069,264,417,39100,13205,1141,2521,86844,20569,11,321,1204,264,6507,16494,942,310,279,3578,13`）、`GEN 512`、`--serve --batch 2 --max-context 262144 --kv q8_0 --vram-reserve-mib 1024`，`sudo -n -u kunweiz`，`HERD_MODULES` 交替 `none` / `turboquant-kv`，3 轮交错（每轮独立进程，间隔 5 s）。结果 `/tmp/dfprobe/kv512.json`，日志 `/tmp/dfprobe/kv512-r{1..6}-*.log`。二进制 md5 `bcb76879b0b361750851351900912bce`，23,747,968 B。

| 轮 | `none` decode tok/s | `turboquant-kv` decode tok/s | tq/none |
|---|---:|---:|---:|
| 1 | 75.94 | 60.54 | 0.7972 |
| 2 | 73.73 | 61.27 | 0.8310 |
| 3 | 76.16 | 61.68 | 0.8099 |

- 均值：`none` 75.28 tok/s（极差 2.43），`turboquant-kv` 61.16 tok/s（极差 1.14）；比值 0.797–0.831，均值 0.812 ⇒ **-18.8%**。
- 间隔 ms（mean / p50 / p95）：`none` 13.17/13.73/18.75、13.56/13.78/20.45、13.13/13.75/18.43；`turboquant-kv` 16.52/17.56/21.64、16.32/17.51/21.51、16.21/17.54/21.30。
- 前 8 token 三组 `none` 与三组 `turboquant-kv` 全部一致：`271, 248068, 198, 8160, 579, 264, 7047, 1817`。
- VRAM 峰值 15378–15413 MiB；启动日志报 10240/10240 专家全驻留（11.5 GiB），本次**无专家溢出**。

### 归因未定，不得当作归并的代价

- 历史 `turboquant-kv` 512-token 值为 69.62 tok/s（`none` 74.59，比值 0.9335，-6.65%，改前二进制 `5395055c…`）。本次 61.16 与之差 12 个百分点。
- 路径事实：`attend()` 的 `key_launch = pos + tokens`（`attention.hip:411`），新 kernel 仅在 `key_launch ≥ 512` 时启用（`attention.hip:421`）。512-token 生成里 pos 只从 22 走到 533，因此只有最后 23 步（pos ≥ 511）进入 `resident_fused_split`。**23 步无法解释整段 12% 的差**。
- 因此本次 -18.8% 只表示「当前二进制 + 这条 22-token prompt + 全专家驻留」下 tq 的代价，**不是 kv_head 归并的测量结论**。要与历史 -6.65% 归因，需「旧二进制 vs 新二进制、同一 prompt、同机同轮」的对照，未做。
- 未测：`--max-context 32768/65536`；满 262144。

### 双并发各 512 token（同二进制）

`/tmp/dfprobe/dual_new.py`（复制 `/tmp/tqbench/dual.py`，仅改输出路径）：固定两条 22/20-token 真实 prompt、`GEN 512 × 2`、`--batch 2 --max-context 262144 --kv q8_0 --vram-reserve-mib 1024`，none 与 tq 各一次，间隔 5 s。结果 `/tmp/dfprobe/dualnew.json`，日志 `/tmp/dfprobe/dualnew-*.log`。

| 组 | wall s | 合计 tok/s | 每流 decode tok/s | TTFT s | 双流 p50 / p95 ms |
|---|---:|---:|---|---:|---|
| none | 13.50 | 75.86 | 39.16 / 39.21 | 0.45 / 0.47 | 27.0 / 32.8 |
| turboquant-kv | 18.48 | 55.43（-26.9%） | 28.36 / 28.35 | 0.44 / 0.45 | 34.2 / 39.7 |

历史（改前二进制 `5395055c…`，同脚本同参数）：none 76.66 / tq 59.86（-21.9%），每流 39.55 → 30.68。新二进制 none 75.86（-1.0%）、tq 55.43（-7.4%）。

### 归因：收益在 prefill，代价在 decode

| 场景 | 新二进制 tq/none | 改前 |
|---|---:|---:|
| 7221-token prefill（耗时） | 2.52× | 2.79× |
| 单流 512 decode | 0.797–0.831 | 0.9335 |
| 双并发 512 decode（合计） | 0.731 | 0.781 |

- 方向一致：kv_head 归并让 **prefill 变快**（-10.1% 耗时），让 **decode 变慢**。
- 机制：prefill 的 grid 第三维 `count = chunk`（每次 4 token）提供并行度；decode 时 `count = 1`，grid 只剩 `dim3(splits≈2–3, kv_heads=2, 1) = 4–6 个 block`，旧 kernel 是 `dim3(splits, heads=16, 1) = 32–48 个 block`。归并后每 block 内 8 个 query head 串行复用一份 V 行，用串行度换掉了并行度。
- 因此**生产形态（`--batch 2`，以 decode 为主）用新 kernel 是净损失**。

## resident_fused_split PMC 与寄存器阻塞修复（2026-11-27）

### PMC 采集（rocprofv3，同二进制 3-bit 无预解包，md5 \`58cf5f2e\`）

命令：2000-token 真实 prompt、\`GEN 8\`、\`--max-context 32768 --batch 2 --kv q8_0 --vram-reserve-mib 1024\`：

\`\`\`sh
rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_LDS SQ_INSTS_VMEM GRBM_GUI_ACTIVE \\
  --kernel-trace --kernel-include-regex resident_fused_split \\
  --replay-mode kernel --kernel-replay-beta-enabled -f csv -o /tmp/pmc/tq -- strata-poly ...
\`\`\`

聚合（650 个 dispatch，kernel 属性 VGPR 48 / SGPR 128 / LDS 9,216 B / workgroup 256）：

| 计数器 | 总量 |
|---|---:|
| GRBM_GUI_ACTIVE（活跃 CU-cycle） | 1,077,512,666 |
| SQ_WAVES | 2,553,832 |
| SQ_INSTS_VALU | 75,180,915,374 |
| SQ_INSTS_SALU | 43,700,057,638 |
| SQ_INSTS_LDS | 11,281,004,382 |
| SQ_INSTS_VMEM | ≈0 |

派生：waves/dispatch 3,929；cycles/CU 1,657,712；**VALU per wave-cycle 0.018**（每 55 cycle 才发一条 VALU）；**SALU/VALU 0.581**；LDS/VALU 0.150；VMEM/VALU ≈0；总指令/wave 50,967。

### 判定

- **不是 H1（occupancy）**：LDS 9,216 B、VGPR 48 ⇒ 每 CU 可驻 7 blocks = 56 waves，waves/dispatch 3,929 也远超「1–2 wave」。
- **不是 H3（LDS 带宽）**：LDS/VALU 仅 0.15。
- **不是 H4（global 延迟）**：VMEM/VALU ≈ 0（q/scales 由 L2 命中，计数上不成为压力）。
- **是 H2（依赖/串行停顿）+ SALU 过重**：VALU 每 wave-cycle 0.018，同时 SALU 达 VALU 的 58%（64-bit 地址运算、循环控制、\`key < end\` 分支）。score 段每 head 的 \`dot\` 是 8 长 FMA 依赖链 + 5 次 \`__shfl_xor\`（每次约 10–20 cycle），8 个 head 串行；每批 4 次 \`__syncthreads\`，softmax 段只有 8 个线程活跃、其余 248 线程空等。

### 修复（已实施，逐位等价）

\`attention.hip\` 的 score 段：把本批 key 的 8 个 K 值与 8 个 scales **读进寄存器一次**（\`kreg[8]\`、\`sreg[8]\`），8 个 query head 复用。每 head 的乘加仍是 \`dot += (q[lane + t*32] * kreg[t]) * sreg[t]\`，t = 0..7 顺序与 \`__shfl_xor 16..1\` 归约树逐字不变 ⇒ 逐位等价；LDS 读 8→1、\`__half2float\` 8→1 per key。未动 barrier 数、shared 布局、V 阶段、merge、decode。

### 实测（\`--batch 2 --kv q8_0 --vram-reserve-mib 1024\`，GEN 8）

| prompt | 档 | \`none\` | 3-bit 改前 | 3-bit 改后 | 比值改前 → 改后 |
|---|---:|---:|---:|---:|---:|
| 2000 token | 32768 | 1449 ms / 1379.9 tok/s | 3145 ms / 635.9 tok/s | **1670 ms / 1197.5 tok/s** | 2.170× → **1.152×** |
| 7221 token | 262144 | 4714 ms / 1531.7 tok/s | 12076–12113 ms / 596–598 tok/s | **9278 ms / 778.3 tok/s** | 2.495–2.521× → **1.968×** |

- 两个档的 8 个输出 token 均与 \`none\` 逐位一致（2000 档 \`2357,1881,27551,1212,14,17,7060,16\`；7221 档 \`32,417,39100,314,1906,295,13205,1396\`）。
- \`ctest --test-dir build-turbo -R turbo3\`：**2/2 PASS**（1.24 s）。二进制 md5 \`30e49ed078f0650fd848dfc4effe4468\`，字节数不变 23,747,968。
- 2000 档 prefill **-47%**（3145 → 1670 ms），262144 档 **-23%**（12076 → 9278 ms）。

### 剩余瓶颈

判据「≤1.5×」在 262144 档未达（1.968×），而 32768 档已达 1.152×。两档差 0.8× 与改前观察一致：来自 \`score_\` 缓冲 64 MiB（\`chunk_ × n_head × max_context × 4 B\`）的缓存行为，与 attention 计算量无关。下一步应针对 \`chunk_\` 4→8/16（\`score_\` 64→128 MiB，VRAM 余量约 991 MiB）或减小 score 缓冲的元素宽度；本轮未实施。

### 未测

### PMC 复采（修复后，同命令/同 prompt/同 \`--max-context 32768\`）

| 计数器 | 改前 | 改后 | 比值 |
|---|---:|---:|---:|
| GRBM_GUI_ACTIVE | 1,077,512,666 | 697,522,236 | **0.647** |
| SQ_WAVES | 2,553,832 | 2,553,968 | 1.000 |
| SQ_INSTS_LDS | 11,281,004,382 | 12,175,801,641 | 1.079 |
| SQ_INSTS_VALU | 75,180,915,374 | **0（采集缺口）** | — |
| SQ_INSTS_SALU | 43,700,057,638 | **0（采集缺口）** | — |

- dispatch 数两轮均为 650，wave 数相同 ⇒ grid 未变，只是每 wave 的工作变少。
- \`GRBM_GUI_ACTIVE\` 降到 **0.647×**，与 rocprof 下的 prefill 3145 → 3006 ms 方向一致（真实无 instrument 的降幅更大：3145 → 1670 ms）。
- 多组复采里 \`SQ_INSTS_VALU\` 与 \`SQ_INSTS_SALU\` 为 0，属 \`--replay-mode kernel\` 的计数器组丢失，**不能**读作「归零」。改用单组 PMC 重采（\`--pmc SQ_INSTS_VALU SQ_INSTS_SALU\`）后拿到：**\`SQ_INSTS_SALU\` 43,700,057,638 → 2,407,567,831（0.055×，降 18 倍）**；\`SQ_INSTS_VALU\` 在该版本仍为 0（该计数器采不到，原因未定），\`SQ_WAVES\` 亦为 0。SALU 降 18× 与 \`GRBM_GUI_ACTIVE\` 0.647×、真实 prefill 3145 → 1670 ms 三者方向一致：修复主要削掉了标量地址/索引开销（\`scales[t]\` 与 \`stage[warp][j]\` 的 64-bit 寻址由每 head 重复改为每批一次）。
- \`SQ_INSTS_LDS\` 反而 +8%：说明编译器原本已把 \`stage[warp][j]\` 的读提升到 head 循环外（LDS 本来就不是每 head 重复 8 次），本轮真正的收益来自 \`__half2float(scales[t])\` 由每 head 8 次降为每批 8 次（VALU），以及由此缩短的依赖链。这一条修正了「LDS 读 8→1」的原假设。

- 512-token 单流 decode（判据 c）：\`none\` 75.1 tok/s、\`turboquant-kv\` 157.3 tok/s，前 8 token 一致。**tq 这一格不可比**：22-token prompt + GEN 512 会复现已记录的 Turbo3 输出退化 + 上游 copy 预测（与 /tq-split-gate 的运行同因），157.3 tok/s 是退化文本上的草稿全中，不是 decode 速率。结构性依据更强：decode 走 \`tokens == 1\` 的三 kernel 路径（\`resident_scores\`/\`resident_softmax\`/\`resident_values\`），本轮只改 \`resident_fused_split\`（\`tokens >= 2\`），故 decode 不受影响。
- \`--max-context 65536\`、\`--batch 1\` 未测。

## V 预解包（2026-11-27，负结果，已回滚）

目标：prefill 每个 chunk（`chunk_ = 4`）都把全部 `key_launch` 个 key 的 V 行重新解包；改为每 (key, kv_head) 解包一次到 fp32 缓冲（`keys × kv_heads × 256 × 4 B`），`resident_fused_split` 从缓冲读 float。

实现：`unpack_values` kernel（一 block 一行、256 线程、与 per-chunk 路径同一 `unpack` 表达式）+ 进程级 `v_stage`（按 `key_launch` 增长、跨层复用、增量解包、graph capture 时回退、`HERD_TURBOQUANT_VSTAGE=0` 可关）。逐位等价：改为只替换 V 值的来源，乘加顺序不变。

| 配置 | prefill（7221-token、GEN 8、`--max-context 262144`） | 比值 |
|---|---:|---:|
| `none` | 4768 ms / 1514.4 tok/s | — |
| 3-bit 改前 | 12076–12113 ms / 596–598 tok/s | 2.495–2.521× |
| **3-bit + 预解包** | **12439–12477 ms / 579–581 tok/s** | **2.610–2.617×** |

8 个输出 token 与 `none` 逐位一致（`32, 417, 39100, 314, 1906, 295, 13205, 1396`），`ctest -R turbo3` 2/2 PASS。

诊断（`HERD_TURBOQUANT_VSTAGE` 默认开启时的 stderr）：
`turboquant-vstage: keys=1024 cap=4096 decoded=1024 rows=0x781faee00000`
⇒ 缓冲分配成功、解包已执行、`v_rows` 非空。`keys=1024` 同时揭示 **prefill 按 1024-token 块调用 `attend`**，`key_launch` 是该块的上界。

结论：**unpack 不是 prefill 的瓶颈**。此前「每 MAC 19.1 ps vs 3.1 ps ⇒ 标量解包占主」的归因被本实验证伪——去掉 unpack 后 prefill 反而慢 3%。真实成本在 split kernel 的乘加/共享内存读循环（每 key 每 head 256 次标量 FMA，无寄存器阻塞），或改为读 fp32 缓冲后暴露的 global 延迟。

已回退：`features/turboquant-kv/src/attention.hip` 恢复 3-bit 无预解包状态（`git checkout`），md5 `58cf5f2ecfbb8732b7b7cf226aad01e9`，`ctest -R turbo3` 2/2 PASS，工作树干净。

机制补充（由 `keys=1024` 与「预解包无收益」共同推出）：prefill 分 1024-token 块，每块 `count = 256` 个 chunk，每个 chunk 都重读该块全部 key 的 V。改为 fp32 后每 key 的字节数从 100 B 涨到 1024 B（10×），而 prefill 时间只涨 3% ⇒ **V 阶段受带宽/延迟约束，不受解包 ALU 约束**；这也解释了为什么去掉 unpack 没有收益：把 ALU 换成 10× 字节的 fload 只是换了同量级的成本。真正的改进必须降低「每 chunk 重读全部 key」这一结构（GEMM 式寄存器阻塞或复用上游 Tensile），而不是降低单次解码成本。

下一步（未实施）：(i) 寄存器阻塞的 QK/PV 微内核（每 warp 载入 8 key × 4 dim 到寄存器、做 32 次 FMA，减少 shared 读与依赖停顿）；(ii) 把 prefill 的 K/V 解包成 fp16 后复用上游 Tensile GEMM —— 需要绕过 turboquant 的 KV 布局，工程量最大但能拿到 `none` 的 0.83 s attention。

## chunk_ 预算的代价与验收（2026-11-27）


### 满载 262144 验收（2026-11-27，none 已完成）

**上下文边界（已实测确证）**：prompt 长度 = `--max-context` 时引擎直接拒绝：

```
READY 262144 stop
ERR prompt (262144 tokens) + max_new (8) exceeds the context (262144)
```

⇒ 可用 prompt 上限 = **262136**（`max_context − max_new`）。修剪版（262,136 token，取自 /prep-262144 的 18 文件非循环拼接）已启动并确认在推进。

**none 配置、262,136-token prompt、GEN 8、`--max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 1024`**（`/tmp/tqbench/full_trim.{out,log}`，md5 `0b8b23ab`）：

| 观测 | 值 |
|---|---|
| 退出码 | **0**（8 个 `T ` 行，无 ERR） |
| 加载 | 11.9 s（页面缓存热）；**10179 / 10240 专家**（11.5 GiB）；VRAM 就绪 16,075,902,976 B ≈ 14.97 GiB |
| prefill | **1,204,601 ms = 217.6 tok/s**（262,136 token） |
| decode | 8 token in 663 ms = 12.1 tok/s，草稿接受 2/2 |
| 输出 | `198, 262, 46369, 1102, 74451, 25, 198, 262` |
| 收尾 | 结束余 980 MiB；0 conversation parked；整进程 wall **1224.8 s** |

prefill 吞吐随上下文长度衰减（同一进程的 `PP` 行）：

| 已读 token | 累计 s | tok/s |
|---:|---:|---:|
| 81,920 | 146.7 | 558.4 |
| 209,715 | 792.4 | 264.7 |
| 241,664 | 1,033.5 | 233.8 |
| 262,136 | 1,204.6 | **217.6** |

**结论（none）**：262,136 token 满载**可跑通**（exit 0、8 token、10179/10240 专家、末余 980 MiB）；首响 **20.1 分钟**（prefill 1204.6 s），吞吐从 7,221-token 的 1,529 tok/s 掉到 217.6 tok/s。这说明 262k 上下文在 RX 6800 上「可加载、可算完」，但交互不可用；生产上应按需缩短上下文。

**turboquant-kv（3-bit、`score_` 512 MiB、chunk_=32）同 prompt 同参数**（`/tmp/tqbench/run_full_trim_tq.{out,log}`）：

| 观测 | 值 |
|---|---|
| 退出码 | **124**（`timeout 1750` 截断，prefill 未完成，无 `T ` 行） |
| 加载 | 10.7 s；**9798 / 10240 专家**（11.0 GiB）；VRAM 就绪 16,119,558,144 B ≈ 15.01 GiB |
| prefill（被截断时） | **156,467 / 262,136 token（59.7%）用了 1,734.7 s**，瞬时 90.2 tok/s |
| 是否 OOM | 否 |

同一进程的 `PP` 吞吐曲线（每行的第 4 列）：

| 已读 token | 累计 s | turboquant tok/s | none 在同量级的 tok/s |
|---:|---:|---:|---:|
| 58,163 | 249.7 | 233.0 | ~600（81,920 时为 558.4） |
| 82,000 | ~380 | — | **558.4** |
| 102,400 | 744.9 | 137.5 | ~450–500（插值，未实测） |
| 156,467 | 1,734.7 | **90.2** | ~300（插值，未实测） |
| 209,715 | — | — | 264.7 |
| 262,136 | — | — | 217.6 |

- **结论（重要）**：7221-token 时 turboquant 的 prefill 是 none 的 1.521×，但**这个比值不能外推到长上下文**。在 10 万 token 量级 turboquant 已跌到 137.5 tok/s（none 在该区间 400–560），在 15.6 万 token 时 90.2 tok/s；按此速率 262,136 token 需约 2,900 s（≈48 分钟），是 none 的 2.4 倍以上。
- 所以 **262k 满载下 turboquant 不可用**：不是 OOM，而是 prefill 时间不可接受。生产上 262k 上下文只能用 `none`；turboquant 的适用区间需要按上下文长度划界（7k 时 1.52×、100k 以上 >3×）。
- 未测：turboquant 在 262,136 的完整 TTFT 与 8 token（被 1750 s 上限截断）；以及 32k/64k 档的比值曲线——这三档是划定适用区间的必要数据。

### 专家槽的代价（已实测）

262144 档、22-token prompt、GEN 8、`--batch 2 --kv q8_0 --vram-reserve-mib 1024`、md5 `0b8b23ab`：

```
strata-poly: loaded in 10.8 s; 9798 of 10240 routed experts in VRAM (11.0 GiB), 3 CPU threads
strata-poly: 990 MiB of VRAM free at the end
```

- **9798 / 10240 常驻专家**（95.7%）。历史 262144 档 `none` 为 10179/10240（`score_` 16 MiB），即 `score_` 16→512 MiB 换掉 **442 个专家槽**（−4.3%）。
- VRAM 峰值 16,124,534,784 B ≈ 15.03 GiB（2 s 采样，`/tmp/tqver/vram.log`）。

### 双并发 decode：收益没有被吃掉（判据通过）

两流各 512 token、22/20-token 真实 prompt、同参数；`/tmp/tqver/dualnew.json`：

| 组 | wall | 合计 tok/s | 每流 decode | 双流 p50 | VRAM 峰值 |
|---|---:|---:|---|---:|---:|
| `none` | 13.64 s | 75.07 | 38.65 / 38.69 | 27.02 / 26.77 ms | 15378.4 MiB |
| `turboquant-kv` | 14.47 s | 70.75 | 36.80 / 36.76 | 28.60 / 28.81 ms | 15378.2 MiB |

- **比值 0.942**（判据 ≥0.85 通过）；历史（`score_` 16 MiB、10179 专家）为 0.930。
- 因此 `chunk_` 预算 128 Mi floats 是**净正收益**：prefill 1.968× → 1.521×，双并发 decode 0.930 → 0.942（专家槽少 442 个只值约 6%，且本轮同批对照下略好于历史，差额在运行间漂移量级内）。

### 结论

- `seams.cpp:84` 的 `128<<20` floats 保留：prefill 收益（−23% 耗时）显著大于专家槽代价（decode 0.942，仍高于 0.930 的历史值）。
- 若将来 VRAM 更紧，`64<<20`（`chunk_`=16 @262144、`score_` 256 MiB，约 220 个专家槽）是未测的折中档；本轮时间不足未测，**不得引用为数据**。

## chunk_ 预算 16→128 Mi floats（2026-11-27，262144 档 prefill 1.968× → 1.521×）

### 归因更正（决定性）

同一 2000-token prompt、同一二进制（md5 `30e49ed0`）、只改 `--max-context`，`resident_fused_split` 的 dispatch 数：
- `--max-context 32768`：**650**
- `--max-context 262144`：**5030**（7.7×）

原因：`seams.cpp:84` 的 `chunk_ = clamp((16<<20) / (n_head × max_context), fewest, rows_)`，32768 下为 32、262144 下为 **4**。所以 262144 档每次 launch 只摊 4 个 token，所有按 launch 计的固定工作（K/V 重读、query 重载、split 求和、merge 寻址）重复 8 倍。此前把差额归为「`score_` 64 vs 8 MiB 的缓存行为」是错的：`score_` 只是随 chunk_ 一起变，真正变量是 chunk_。

`TCC_HIT/TCC_MISS/TCC_EA_*` 在 gfx1030 上采不到（全 0），本轮以 dispatch 数与 `GRBM_GUI_ACTIVE` 为判据。

### 改动

`features/turboquant-kv/src/seams.cpp:84`：预算 `16<<20` → `128<<20` floats（`score_` 64 MiB → 512 MiB；VRAM 余量约 991 MiB）。262144 下 `chunk_` 回到 **32**，与 32768 档一致。`score_` 尺寸由上游 `flint.cpp:174` 按 chunk_ 同步计算，无需改上游。

### 实测（`--batch 2 --kv q8_0 --vram-reserve-mib 1024`，GEN 8，温度 0）

| 场景 | `none` | turboquant-kv 改前 | turboquant-kv 改后 | 比值 |
|---|---:|---:|---:|---:|
| 7221 token, max-context 262144 | 4721 ms / 1529.5 tok/s | 9278 ms / 778.3 | **7181 ms / 1005.6** | 1.968× → **1.521×** |
| 2000 token, max-context 262144 | 未测本轮 | — | **1702 ms / 1175.4** | — |
| 2000 token, max-context 32768 | 1449 ms / 1379.9 | 1670 ms / 1197.5 | **1628 ms / 1228.6** | 1.152× → **1.124×** |

- 7221 档 8 token 与 `none` 逐位一致：`32, 417, 39100, 314, 1906, 295, 13205, 1396`（`LEAD8-IDENTICAL`）。
- `ctest -R turbo3` 2/2 PASS。
- 32768 档也小幅改善（1670 → 1628 ms），因为该档 chunk_ 仍 32、只是 score 缓冲更大。

### 判定与剩余

- 判据 ≤1.5× **未正式达到**（1.521×，差 0.02）；但相对改前 1.968× 已改善 23%，且与 32768 档（1.124×）的差距从 0.82× 收窄到 0.40×。
- 代价：`score_` 512 MiB，会挤压 elastic 专家槽（本轮未记录槽数，日志无 experts 行）。
- 剩余差额需在同一二进制上再取一次 profile；候选：K 的 shared staging 每 chunk 重读、`resident_fused_merge` 的 258-float record 寻址、以及 q 的每 chunk 重载。



按用户方向：**不改位宽，专攻 3-bit 的 prefill 性能**。4-bit 一节保留为历史；当前二进制已回退到 3-bit（`git checkout 9e86764 -- features/turboquant-kv/src features/turboquant-kv/tests`，ctest 2/2 PASS，md5 `58cf5f2ecfbb8732b7b7cf226aad01e9`，23,747,968 B）。

### 参数

7221-token 真实 prompt（`/tmp/tqbench/long_ids.json`）、`GEN 8`、`--max-context 32768 --batch 2 --kv q8_0 --vram-reserve-mib 1024`、`rocprofv3 --kernel-trace --stats`。两配置同 prompt、同二进制、间隔 3 s；8 个输出 token 完全相同（`32, 417, 39100, 314, 1906, 295, 13205, 1396`）。

### 两份账本

| | `none` | `turboquant-kv`（3-bit V） |
|---|---:|---:|
| GPU 总时间 | 3.830 s | 8.100 s |
| dispatch 总数 | 22,960 | 24,066 |
| attention 部分 | 827.3 ms | 5,109.9 ms |
| 非 attention 部分 | 3.003 s | 2.991 s |

attention 明细：

| `none` | 时间 | n | `turboquant-kv` | 时间 | n |
|---|---:|---:|---|---:|---:|
| `attn_softmax_block_kernel` | 51.8 ms | 510 | `resident_fused_split` | 5,026.4 ms | 2,280 |
| `Cijk_Alik_Bljk_HSS`（Tensile GEMM，QK） | 510.9 ms | 510 | `resident_fused_merge` | 83.5 ms | 2,280 |
| `Cijk_Ailk_Bljk_HSS`（Tensile GEMM，PV） | 264.6 ms | 500 | — | — | — |
| **合计** | **827.3 ms** | | **合计** | **5,109.9 ms** | |

非 attention 的其余 kernel 逐一对应且差 <1%：`i8m_kernel<8,8>` 924.9 vs 930.1 ms（n=2170 两侧相同）、`gdn_state_reg_kernel<4>` 393.3 vs 394.8、`i8m_kernel<18,8>` 494.7 vs 495.1、`i8m_kernel<21,8>` 181.2 vs 181.7、`gemm_tile_kernel<32,64,4,4>` 67.2 vs 68.1。⇒ 测量噪声可忽略，差额全部在 attention。

### 差额构成

- GPU 总差：8.100 − 3.830 = **4.270 s**；attention 差：5,109.9 − 827.3 = **4.283 s**。两者吻合到 0.3%，即 **100% 的额外 GPU 时间来自 attention**（`resident_fused_split` 占 tq 总 GPU 的 62.1%）。
- dispatch 差：24,066 − 22,960 = 1,106 次（attention 侧 4,560 vs 1,520）。按每次固定开销 ~3 µs 计约 3.3 ms，**不足以解释 4.28 s**；主因是每元素成本。

### 每元素成本

因果 attention 的乘加数：pair = 7221×7222/2 = 26.07 M，× kv_heads 2 × head_dim 256 × 2（K 与 V 各一次乘加）= **26.7 G MAC**，10 层 full attention 已含在 pair 的层数口径中按层重复（本表按每层独立计：26.07 M × 10 层 × 2 × 256 × 2 = 267 G MAC）。

| | 时间 | 每 MAC |
|---|---:|---:|
| `none`（fp16 prepared K + Q8 V，Tensile/softmax 三 kernel） | 827.3 ms | 3.1 ps |
| `turboquant-kv`（Q8_0 K + 3-bit V，每元素运行时解包） | 5,109.9 ms | 19.1 ps |
| 倍数 | 6.18× | 6.18× |

机制：`none` 的 prefill attention 读的是**已 prepared 的 fp16 K**（上游 `attn_softmax_block_kernel` + 两次 Tensile GEMM，硬件友好的矩阵乘），V 由 GEMM 直接处理；`turboquant-kv` 在同一内循环里对每个元素做 `int8→float`（K）与 `3-bit 索引→查表→乘符号→乘 norm`（V）的标量解包，再做 FMA。计算量相同，**指令数与字节效率差约 6×**。

### 墙钟与 max_context 的耦合

| `--max-context` | `none` prefill | `turboquant-kv` prefill | 比值 |
|---|---:|---:|---:|
| 32768（本轮） | 5,109 ms / 1413.5 tok/s | 9,278 ms / 778.3 tok/s | **1.816×** |
| 262144（历史） | 4,791–4,813 ms / 1500–1507 tok/s | 12,076–12,113 ms / 596–598 tok/s | **2.495–2.521×** |

⇒ 262144 与 32768 之间的 0.68× 差额不在 attention 计算量，而在 `score_` 缓冲尺寸（`chunk_ × n_head × max_context × 4 B`：16.8 M floats = 64 MiB vs 8 MiB）导致的缓存/带宽行为。**做 prefill 优化时必须在这一维上验证，不能只用 32768 的比值外推。**

### 优化候选（按预期收益/风险，均未实施）

1. **V/K 预解包 pass（最高预期收益）**：prefill 的每次 forward 前，把本层要用的 V（3-bit）与 K（Q8_0）解码成 fp16 临时缓冲（`n_cell × kv_heads × 256 × 2 B`：7221 token 时 7.4 MiB/层，262144 时 268 MiB/层 × 10 层 = 2.68 GiB，需按层复用单缓冲），attention 内循环只读 fp16。理论把 attention 从 5.11 s 拉回接近 `none` 的 0.83 s + 一次 unpack pass（按 267 G 元素 / 13.8 Tops ≈ 0.02 s 量级，上界远低于 4.28 s）。需改 `seams.cpp` 的 alloc 与 `attention.hip` 的 `attend` 入口，不改 KV 存储格式。
2. **增大 `chunk_`（4→8/16）**：dispatch 2,280 → ~1,140/570，并扩大 shared 复用窗口；但本轮账本显示 dispatch 固定开销只占 ~3 ms，收益主要在缓存行为。约束：`score_ = chunk_ × n_head × max_context × 4 B`，262144 下 4→8 需 64 → 128 MiB，当前 VRAM 余量约 991 MiB，可行；须先确认 morph 的 `alloc_caches` 是否分配 `score_`。
3. **prefill 用旧 per-head split kernel 的 A/B**：grid 大 8×，但 unpack 次数也多 8×，理论不优于 (1)；只作为 (1) 落地前的对照基线。
4. **K 与 V 解包分到不同 warp/阶段**：减少 shared 争用，收益上限受 ALU 总量约束。

### 未测

- 上述四个候选均未实施、未测收益。
- 262144 下的双配置账本（本轮为控制 rocprofv3 开销用 32768；两者的比值差已在上表列出，但 262144 的 kernel 分解未取）。
- `--batch 1`、`--max-context 65536`。

## V 位宽 3→4 bit（2026-11-27）

> 按用户方向决定回退：不改位宽，专攻 3-bit 的 prefill 性能。本节保留为历史。

### 格式

- `Block` 由 `__half norm`（2 B）+ `qs[32]+qh[16]`（48 B，3-bit）改为 `__half norm` + `qs[64]`（64 B，每字节 2 个 4-bit 索引，低半字节在前）= **66 B/128 dim**；`static_assert(sizeof(Block)==66)`。256-dim 头 100 → **132 B**；K 仍为 Q8_0 行（544 B/行为 32 dim），未改。
- 码本：16 级 Lloyd-Max（4001 点网格、60 轮、单位方差高斯、sigma=1/sqrt(128) 尺度），MSE 0.00959222 / SQNR 20.18 dB；3-bit 现有表为 MSE 0.03454922 / 14.62 dB（已达 8 级理论极限），即 **+5.57 dB**。
- `nearest` 二分由 7 个中点扩到 15 个；encode 的打包由 `qs[32] 4×2-bit + qh[16] 8×1-bit` 改为 `qs[64] 2×4-bit`；decode 索引读取同步改。WHT、符号表、norm 校正、attention kernel 的乘加顺序均未改。
- 行大小记账：`seams.cpp` 的 `value_row_size` 由 `/128*50` 改为 `/128*66`；`attention.hip` 的全部 V 行偏移 100→132、50→66（`resident_values`、`resident_fused_split`、`resident_fused_merge` 三处）。

### 质量验收（`--batch 2 --max-context 262144 --kv q8_0 --vram-reserve-mib 1024`）

Teacher-forced 9 样本（22-token 真实 prompt + 8 decode token，vocab 248320）：

| 配置 | mean KL | max KL | top-1 | 判定 |
|---|---:|---:|---:|---|
| 3-bit V（改前） | 0.00591 | 0.02644 | 8/9 | FAIL（0.95 门槛） |
| **4-bit V** | **0.00426** | **0.01234** | **9/9** | **PASS** |

512-token 贪心（同一 prompt，temperature=0）：

| 配置 | 与 `none` 首个分叉 | uniq | 最优周期 | 匹配率 | 最长连续匹配 |
|---|---:|---:|---:|---:|---:|
| `none` | — | 136 | 91 | 0.088 | 29 |
| 3-bit V | 第 23 token | 47 | 55 | **1.000** | **457** |
| **4-bit V** | 第 4 token | 155 | 9 | **0.060** | **8** |

- 3-bit 的 period-55 完全周期退化**已消除**（匹配率 1.000 → 0.060，最长 457 → 8）。
- 4-bit 仍有数值偏差：与 `none` 第 4 token 分叉（比 3-bit 的第 23 更早），但不再级联成周期。属贪心对单步误差的正常敏感，不是质量崩塌。

### 性能

| 场景 | `none` | 4-bit V | 比值 | 3-bit V 参照 |
|---|---:|---:|---:|---:|
| 7221-token prefill | 4812 ms / 1500.7 tok/s | 11993 ms / 602.1 tok/s | 2.492× | 2.495× |
| 单流 GEN 512 decode | 74.0 tok/s | 68.6 tok/s | 0.927 | 0.930（分流后） |
| 双并发各 512（合计，2 轮） | 73.70 / 74.91 tok/s | 59.77 / 60.40 tok/s | **0.811 / 0.806** | 0.930 |

- 双并发两轮顺序 `none, tq`，wall 13.89/17.13 s 与 13.67/16.95 s；每流 37.97/38.01 → 30.65/30.68 与 38.60/38.64 → 30.95/30.95；双流 p50 27.1 → 28.0 ms。
- 4-bit 的 V 行 132 B/头 vs 3-bit 100 B（+32% 带宽），双流同时读 V 时带宽受限更明显，因此双并发代价（-19%）大于 3-bit（-7%）。这是质量的直接价格。

- prefill 比值与 3-bit 相同（2.492 vs 2.495），**4-bit 的 +32% V 解码量在 prefill 里无额外代价**；7221-token 前 8 token 与 `none` 逐位一致。
- 显存：V 部分 250 → 330 MiB/序列（262144 × 10 层 × 100/132 B）；仍远低于 Q8 V 的 1360 MiB。
- 单测 `ctest -R turbo3`：**2/2 PASS**（含 `max_keys=1026` 走归并、`tokens=1` 走三 kernel 的用例）。二进制 `build-turbo/upstream/strata-poly` md5 `cd727c85ce5183702efd8e03efc0d60d`，23,747,968 B。

### 未测

- 满 262144 填充；2047+ 前缀的退化起点。
- `--batch 1` 与 `--max-context 32768/65536` 下的 4-bit 表现。
- 5-bit（32 级，82 B/128 dim，理论 +10.41 dB）未实现——4-bit 已达 top-1 9/9，无必要。

## Turbo3 V 长序列退化定位（2026-11-27）

同一 prompt（`/tmp/tqbench/long_ids.json` 前 22 token）、`GEN 512`、`temperature=0`、`--batch 2 --max-context 262144 --kv q8_0 --vram-reserve-mib 1024`、`build-turbo/upstream/strata-poly` md5 `58cf5f2ecfbb8732b7b7cf226aad01e9`，三配置各一个独立进程、间隔 5 s：

| 配置 | 不同 token | 最优周期 | 周期匹配率 | 最长连续匹配 | 与 `none` 首个分叉 |
|---|---:|---:|---:|---:|---:|
| A `HERD_MODULES=none` | 136 | 91 | 0.088 | 29 | — |
| B `turboquant-kv`（Turbo3 V + Q8 K） | 47 | 55 | **1.000** | **457** | 第 23 token |
| C `turboquant-kv` + `HERD_TURBOQUANT_DIAG_Q8=1`（Q8 V + Q8 K） | 215 | 120 | 0.064 | 22 | 第 88 token |

Teacher-forced logits（`herd-sage-logits`，22-token prompt + 8 decode token = 9 样本，vocab 248320，`tests/compare_logits.py`，阈值 mean KL ≤ 0.01 / max KL ≤ 0.1 / top-1 ≥ 0.95）：

| 对照 | mean KL | max KL | top-1 | 判定 |
|---|---:|---:|---:|---|
| B vs A | 0.00591 | 0.02644 | 8/9 = 0.889 | FAIL |
| C vs A | **0** | **0** | **9/9** | PASS |

结论：

- **Turbo3 V 是唯一误差源。** C 与 A 的 logits 逐位相同（KL = 0）——K（Q8_0 行）、attention kernel、V 的解码路径本身都不引入任何数值差异，只有 Turbo3 的 V 行近似会。
- 单步误差不大（mean KL 0.0059、9 步里 8 步 top-1 一致），但贪心解码会级联：第 23 个 token 选错后进入高重复吸引子，512 token 退化成 period-55 完全周期序列；上游复制预测（`main.cpp:567,583`）因此在周期文本上几乎全中（`drafts accepted 408 of 414`），把退化放大成 152.9 tok/s 的假速率。
- 生产决策：`scripts/serve-sage-a1p5.sh` 默认 `HERD_MODULES` 改为 `none`。需要省约 0.85 GiB KV 时显式设 `HERD_MODULES=turboquant-kv`，并接受退化风险。
- 命令与产物：`/tmp/tqqual/run.sh`；输出 `/tmp/tqqual/{A,B,C}.out`、日志 `/tmp/tqqual/{A,B,C}.log`；logits `/tmp/tqqual/logits-{none,tq,q8v}.bin`。
- 未测：更长的 2047-token prompt 下退化起点、`--batch 1`、以及 Turbo3 质心表重训或 V 改 4-bit 的替代方案。

## TurboQuant 3-bit 净收益核算（2026-11-27）

基准：262144 上下文、`--batch 2 --kv q8_0 --vram-reserve-mib 1024`、10 层 full attention、kv_heads=2、head_dim=256、md5 `e5238b5c`。

| 项 | 字节 | 兑现时机 |
|---|---|---:|
| (a) V 行 Q8_0→3-bit 省（344 B/token/layer） | **860.0 MiB** @262144 | 随上下文逐 token 增长才兑现 |
| (b) `score_` 64→512 MiB（chunk_ 4→32） | **+448 MiB** | 加载时一次性 |
| (c) 名义净省 (a)−(b) | 412.0 MiB | 仅当 KV 池按 max_context 预分配 |
| (d) 实测专家槽 | 10179 → **9798**（−381） | 加载时 |
| (e) 隐含每槽 (448+41.6)/381 | 1.067 MiB | — |

关键事实：加载时 VRAM 只差 **+41.6 MiB**（14.97 → 15.01 GiB），而 `score_` 多占 448 MiB ⇒ **KV 池随上下文懒分配，加载时没有 KV 可省**。因此 (a) 的 860 MiB 在专家已装载后才逐步释放，无法再换成专家槽；(c) 的 412 MiB 名义净省运行时表现为更多空闲 VRAM，不提升常驻专家数。

代价：prefill 7,221 token **1.521×**（7181 vs 4721 ms）；262k 满载**不可用**（1750 s 只到 59.7%、90.2 tok/s）；双并发各 512 连续两轮 **0.824 / 0.893**（r1 none 75.55 → tq 62.28，每流 32.21/32.22，p50 28.8/29.06 ms；r2 none 74.91 → tq 66.89，每流 34.66/34.71，p50 28.37/28.39 ms）。α_l2 轮为 0.942。三轮跨度 0.82–0.94，`none` 极稳（74.91–75.55），波动全在 `turboquant-kv`（62.28–70.75）⇒ decode 代价 −6% ~ −18%，单次不可引用，取上界与下界。

结论：在 262144 + 16 GiB 这份部署上，**3-bit TurboQuant 的净显存收益无法兑现，只留下延迟代价**。值得的情形只有两种：(i) KV 池必须按 max_context 预分配且 `none` 会 OOM——本机 262,136 满载 `none` 完成后仍余 980 MiB，未发生；(ii) 把 `score_` 预算降回 64 Mi（`chunk_`=4）：名义净省回到 860 MiB、专家槽回到 10179，但 prefill 回到 1.97×。

## V 行最小二乘尺度（2026-11-27）

### 推导

encode 的线性部分 `A = (1/√128)·S2·H·S1` 为正交阵（H·Hᵀ = 128·I），故 `y = A x / norm`、`x̂ = norm'·Aᵀc`。最小化 `‖x − α·Aᵀc‖²` 得

`α_ls = ⟨x, Aᵀc⟩ / ‖Aᵀc‖² = norm·⟨y, c⟩ / ‖c‖²`

原实现存 `α_l2 = norm / ‖c‖`（`recon = √Σc²`），仅在 y ∝ c 时相等；实测 `‖y‖ = 1`、`‖c‖ ≈ 0.332`，故 α_l2 系统性偏大。fp16 安全（α_ls ∈ [0,3]·norm，与 α_l2 = 3.01·norm 同量级）。

### 改动（不改位宽、行大小 50 B、质心表、WHT/符号表、attention kernel）

`src/turbo3.hip` encode：新增 `__shared__ float yq[128]`；`nearest` 的实参先落到 `yq[lane]`；`lane==0` 段同时求 `Σc²` 与 `dot = Σ yq[i]·c_i`，存 `dst->norm = dot > 0 && sum > 1e-20 ? norm·dot/sum : (sum > 1e-10 ? norm/√sum : norm)`（dot ≤ 0 退回 L2 尺度以避符号翻转）。decode 一字未改。`tests/turbo3_reference.hpp` 的 CPU 参考实现同步为 α_ls（否则 codec 的 1-ULP norm 断言失败）。

### 质量（teacher-forced 9 样本 = 22-token prompt + 8 decode token，vocab 248320）

| 配置 | mean KL | max KL | top-1 |
|---|---:|---:|---:|
| 3-bit α_l2（改前） | 0.00591 | 0.02644 | 8/9 |
| **3-bit α_ls** | **0.00565** | **0.02558** | **9/9** |

判据 mean ≤ 0.01 / max ≤ 0.1 / top-1 ≥ 0.95 ⇒ **PASS**。top-1 首次达到 9/9。

### 512-token 贪心（temperature=0、22-token 真实 prompt、`--batch 2 --max-context 262144 --kv q8_0 --vram-reserve-mib 1024`）

| 配置 | 与 none 首个分叉 | uniq | 最优周期 | 匹配率 | 最长连续匹配 |
|---|---:|---:|---:|---:|---:|
| `none` | — | 136 | 91 | 0.088 | 29 |
| 3-bit α_l2（改前） | 第 23 | 47 | 55 | **1.000** | **457** |
| **3-bit α_ls** | **第 47** | **141** | 38 | **0.112** | **10** |

- period-55 完全周期（匹配率 1.000、最长 457）消失；匹配率 0.112、最长 10，与 `none` 同量级。
- 分叉点从第 23 后移到第 47，前 8 token 与 `none` 逐位一致。

### 状态

`ctest --test-dir build-turbo -R turbo3` **2/2 PASS**；二进制 `build-turbo/upstream/strata-poly` md5 `e5238b5c25a27e7d1a884ab32d870be1`。性能回归（7221-token、`--max-context 262144`、GEN 8）：`turboquant-kv` prefill **7190 ms / 1004.4 tok/s**，与 α_l2 时的 7181 ms / 1005.6 tok/s 相同（差 0.1%，噪声内）⇒ encode 多出的 128 次乘加无代价；8 token 与 `none` 逐位一致。**未测**：双并发 512 比值。

## decode 分流（2026-11-27）

`attend()` 的归并门槛加入 `tokens >= 2`（`attention.hip:448`）：逐 token 的 decode 走旧三 kernel 路径（`resident_scores` / `resident_softmax` / `resident_values`），prefill 与 guess block（`tokens >= 2`）仍走 kv_head 归并。分流键是 `tokens` 而不是 `count`，因为归并的 258-float record 与三 kernel 的 per-key 行共用同一个 `score` 缓冲，一次调用只能有一种布局。

- 单测：`ctest --test-dir build-turbo -R turbo3` 2/2 PASS，新增 `run_case(16,2,1,1023,1026,...)`（tokens=1、key_launch=1024、hpb=8；改前进归并，分流后必须走三 kernel）。
- 二进制 md5 `58cf5f2ecfbb8732b7b7cf226aad01e9`，23,747,968 B；脚本 `/tmp/tqgate/measure.py`、`/tmp/tqgate/one.py`，日志 `/tmp/tqgate/*.log`。

| 场景 | none | turboquant-kv | 比值 | 判据 | 结论 |
|---|---:|---:|---:|---|---|
| 7221-token prefill TTFT | 4.83 s | 12.05 s | 2.495× | ≈2.52 | 保持 |
| 双并发各 512 合计 | 75.97 tok/s | 70.63 tok/s | **0.930** | ≈0.78 | 恢复（回归版 0.731） |
| 单流 GEN 512（引擎自报） | 74.1 / 74.0 tok/s | 152.9 / 151.5 tok/s | **2.06×** | ≈0.93 | **不可比，见下** |

- 双并发：wall 13.48 s vs 14.50 s；每流 39.07/39.12 → 36.28/36.31 tok/s；双流 p50 26.98 → 27.27 ms；草稿接受 `69 of 133` → `59 of 135`，两侧同量级。
- 单流 `turboquant-kv` 的 152.9 tok/s 与 `drafts accepted 408 of 414` 同时出现（`none` 为 `65 of 106`）。**已定位**：tq 这一轮的 512 个输出 token 退化成完全周期序列——`uniq=47`（none 136）、`best_period=55`、该周期匹配率 `1.000`、最长连续匹配 457 步（none：period 30、匹配率 0.054、最长 4）。上游的重复/复制预测（`main.cpp:567` `repeats.propose`、`:583` `blocks = engine.drafts() && room && !(k == widest-1 && policy.lookup_rate(match) >= 0.9)`）在周期文本上几乎全中，于是草稿被直接采用。因此这一格测的是**输出退化 + 上游 copy 快速路径**，不是 kernel 解码速率，也不是分流的效果。
- 该退化不是本次改动引入：分叉发生在第 23 个 token（`key_launch ≈ 45 < 512`），两点都走同一三-kernel 代码，K 归并与分流在该点都不执行。它属于 Turbo3 V 的 3-bit 质心量化在贪心解码上的质量缺陷，历史验收只比前 8 个 token，所以一直没暴露。**这是比分流更重要的待办：Turbo3 的 KL/top1 与长序列退化需独立评估。**
- 512 token 全序列与 `none` 在第 23 个 token 分叉（前 22 一致）。该点 `key_launch ≈ 45 < 512`，两配置走同一三-kernel 代码，所以分叉属 Turbo3 V 的 3-bit 有损量化在贪心解码上的累积，与本次分流无关；历史验收口径只是前 8 token。
- 未测：`tokens >= 2` 且 `count == 1` 的尾批（如 tokens=5、chunk=4）是否仍慢于三 kernel；满 262144。

## 最终四方 A/B（2026-11-28，`1de183ff`）

装置与正确口径见 `features/dflash2/VERIFICATION.md` 的「最终 512-token 四方 A/B」一节：`tools/bench_modules.py --mode single --batch 0 --no-graphs --max-new 512`，32-token 真实 prompt，`--vram-reserve 512 --expert-gpu-reserve-mib 0`，页缓存热（load 11.8–12.1 s）。二进制 md5 `1de183ff8028780863f3ca54cfb44b39`（同时含两模块，18 seam）。

| 配置 | decode tok/s | 相对 none | prefill tok/s | p50 / p95 ms |
|---|---:|---:|---:|---|
| none | 75.94 / 75.98（两轮） | 1 | 88.72 | 13.51 / 16.72 |
| turboquant-kv | 78.01 / 78.03 | **1.0273 / 1.0270** | 88.40 | 13.62 / 16.73 |
| dflash2 | 47.32 | 0.6231 | 59.82 | 3.97 / 54.95 |
| turboquant-kv + dflash2 | 47.44 | 0.6247 | 60.77 | 4.88 / 50.57 |

- **tq 打赢裸跑 2.7%，正向与反向顺序一致（漂移 <0.05%）**，first8 逐位相同，`uniq/period` 不劣于 none（150/20/9 vs 228/40/7）。
- both/dflash = **1.0025**：tq 在 dflash2 的 `--batch 0` 单流路径上没有额外代价，prefill 还快 1.6%；叠加的瓶颈完全在 dflash2 一侧。
- 单流 512 此前只有 0.96–0.97 的记录；D12 融合 kernel 在 32-token prompt、513 步短序列上是 **1.027×**。65k 的 1.24–1.38× 是长上下文 KV 带宽收益，不是同一件事，禁止混用。
- dflash2 的 15.5 ms/次捕获簿记与 35.4 ms/轮草稿成本见 dflash2 侧记录；两项之和 50.9 ms 与 3.03 tok/轮 的乘积关系决定它当前必输。

原始数据 `/tmp/final-a/{s1,s2,s3}.json`，日志 `/tmp/final-a/{s1,s2,s3}/*.log`。

## score 缓冲预算 16<<20 → 128<<20 复测与回退（2026-11-29）

`features/turboquant-kv/src/seams.cpp` 的 `chunk_` 预算由 `16<<20` floats（64 MiB）提高到 `128<<20`（512 MiB），运行参数 `--max-context 524288 --batch 2 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`，经 HTTP 接口实测：

| 指标 | 64 MiB | 512 MiB |
|---|---:|---:|
| prefill 3250 tok | 1750.4 tok/s | 1751.7 tok/s |
| decode 128 tok（两轮） | 71.0 / 73.9 tok/s | 71.1 / 74.0 tok/s |
| 启动后显存 | 15.04 GiB | 15.48 GiB（+449 MiB） |
| 专家槽 | 10240/10240 | 10240/10240 |

`chunk_` 由 2 提到 16（attention dispatch 数约 /8），prefill 与 decode 均在噪声内（+0.07% / +0.1%），**零收益**。显存 +449 MiB 直接压缩 524288 满载的 KV 余量（启动后只剩约 0.48 GiB）。判定：**已回退**到 `16<<20`，二进制 md5 恢复 `a14a50673feb7ef7365416dab695d7b0`。

历史 262144 下同一预算曾把 7221-token prefill 从 1.968× 拉到 1.521×（见上）；本次 524288 复测没有复现该收益，原因未查——怀疑当前二进制已含 D12 融合 kernel，dispatch 开销不再是 prefill 瓶颈，也可能与 prompt 长度（3250 vs 7221）和测量口径有关。后续若要提速长 prefill，不要重复这条路径，优先降 `--max-context`（chunk_ 免费变大）或改融合 kernel。



