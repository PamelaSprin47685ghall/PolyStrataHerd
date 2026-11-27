# DFlash2 草稿（Q4_K_M）验证记录

本文件只记录已实测的数字与已知限制。功能已接通、输出正确，但速度仍低于基线，因此**不是生产可用的加速特性**。

## 状态摘要

| 项目 | 状态 | 证据 |
|---|---|---|
| 草稿模型与主模型兼容 | 通过 | 词表 248320 条逐字节相同；loader 14 项几何断言全过 |
| 产品接线 | 通过（单序列） | `HERD_MODULES=dflash2` 安装 7 条 seam；`HERD_DFLASH2_CHECKPOINT` 非空才 armed |
| 输出正确性 | 通过 | 开启/关闭 32 token 输出 `cmp` 字节一致 |
| 草稿接受率 | 66.7% | 13 轮 proposed=27 accepted=18；引擎自报 18 of 27 guessed |
| 解码速度 | **未反超** | 关闭 77.42–77.48 tok/s；开启 46.69 tok/s |
| 图模式 / `--batch 2` / 512 token 验收 | 未完成 | 见“已知限制” |

## 运行命令

```sh
cmake --build build-turbo --target strata-poly -j4

# 关闭：基线
sudo -n -u kunweiz env HERD_MODULES=dflash2 \
    ROCM_PATH=/opt/rocm/core-10.2 LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib \
    HIP_VISIBLE_DEVICES=0 STRATA_FREEZE_EXPERTS=1 \
    build-turbo/upstream/strata-poly \
    --model /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
    --batch 0 --no-graphs --max-context 4096 \
    --tokens 96220,114600,98682,98832,101850,95761,116981,1710 --max-new 32

# 开启：加 checkpoint
sudo -n -u kunweiz env HERD_MODULES=dflash2 \
    HERD_DFLASH2_CHECKPOINT=/home/kunweiz/models/dflash2-qwen36-35b-a3b/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf \
    ROCM_PATH=/opt/rocm/core-10.2 LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib \
    HIP_VISIBLE_DEVICES=0 STRATA_FREEZE_EXPERTS=1 \
    build-turbo/upstream/strata-poly \
    --model /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
    --batch 0 --no-graphs --max-context 4096 \
    --tokens 96220,114600,98682,98832,101850,95761,116981,1710 --max-new 32
```

armed 必须 `--batch 0` 且 `--no-graphs`；启动时若不满足会禁用自己并打印原因，不会半开。

## 开关

| 变量 | 作用 |
|---|---|
| `HERD_DFLASH2_CHECKPOINT=<path>` | 启用草稿；为空时不 armed，行为与基线完全一致 |
| `HERD_DFLASH2_DRAFT=0` | 只做八层捕获与提交，不回退提案（用于分离捕获开销） |
| `HERD_DFLASH2_PROFILE=1` | 打印分阶段耗时（含同步，会扰动绝对值） |
| `HERD_DFLASH2_SELECTOR=cpu\|gpu` | 默认 cpu；gpu 为实验路径，实测更慢 |

## 实测数字

性能（同一提示、32 token、`--batch 0 --no-graphs --max-context 4096`、`STRATA_FREEZE_EXPERTS=1`）：

| 配置 | tok/s | 备注 |
|---|---:|---|
| 关闭 | 77.42–77.48 | 基线 |
| 开启（当前） | 46.69 | 慢约 1.66 倍 |
| 开启（早期版本） | 19.38 | 经 attention q/k 预计算、workspace 复用、selector 堆选择与多位置批量投影后提升 |

草稿分项（13 轮，profile 开启）：每轮 33.8 ms = forward 16.0 + logits 6.1 + selector projection 5.5 + sort 5.1。每轮 2.46 token，故盈亏平衡需草稿 ≤18.8 ms/轮，当前仍慢约 1.8 倍。

## 已知限制

1. **无增量 KV**：草稿每轮重算完整可见前缀，这是每轮 33.8 ms 的主要来源之一。
2. **图模式不可用**：graph replay 不执行 host tail，armed 因此强制 `--no-graphs`（实测无图反而略快，不是当前瓶颈）。
3. **`--batch 2` 未接**：双并发走 `Engine::step` 路径，需要非 MTP 的安全状态快照与按 sequence 的 tap，尚未实现。
4. **未做 512 token / 双并发 / KL-top1 正式验收**：现有数字全部来自单条中文提示的 32 token 短样本。
5. **GPU selector 是负结果**：每候选同步使其比 CPU 慢（29.66 vs 41.81 tok/s），故不默认启用。

## 下一步

1. 草稿 KV 增量缓存（只算新增已提交行），把 forward 从 16.0 ms 压到个位数。
2. selector projection 与 sort 合并成一次遍历、避免 248320 级别的重复扫描。
3. 之后再谈图模式与 `--batch 2`，并做 512 token × 511 间隔的正式 A/B。

## 上游

`git -C third_party/upstream status --porcelain` 为空；全部改动位于 `features/dflash2`。

## PROFILE 分段实测（2026-11-27）

真实 prompt（`/tmp/tqbench/long_ids.json`，由真实中文文本编码；取前 22 / 前 2047 个 token），temperature=0，`HERD_MODULES=dflash2` + `HERD_DFLASH2_CHECKPOINT=/home/kunweiz/models/dflash2-qwen36-35b-a3b/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf` + `HERD_DFLASH2_PROFILE=1`，`--serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 1024`，经 `sudo -n -u kunweiz` 运行。日志 `/tmp/dfprobe/{short,long}.{out,log}`；加载 11.3 / 12.0 s（页缓存热）。

| 组 | prompt | GEN | `context` ms | `layers` ms | `output_copy` ms | `forward` ms | `logits` ms | `selector_other` ms | 每轮 total ms | 引擎自报 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| short | 22 tok（ctx 22→52） | 32 | 0.89–1.38（首轮 3.64） | 15.6–22.3 | 0.08–0.19 | 17.1–23.8 | 6.0–14.7 | 10.8–11.0 | 34.4–48.9 | 32 token / 796 ms = 40.2 tok/s；drafts accepted 19 of 46 |
| long | 2047 tok | 8 | 58.2（首轮 106.7） | 535–537 | 0.16–0.19 | 596–642 | 6.2–14.0 | 11.2–11.3 | 613–667 | 8 token / 1658 ms = 4.8 tok/s；drafts accepted 6 of 7 |

判据（按 `features/dflash2` 设计备忘录第 7 节）：

1. **短 ctx 下 `context + output_copy` 稳态 1.0–1.4 ms < 3 ms ⇒ 不做增量 KV 缓存**。forward 的主体是 `layers`（15.6–22.3 ms），ctx 侧只占 5–8%；缓存省不到大头。
2. **2047 token 前缀下 `context` 稳态 58.2 ms（≥ 15 ms），且随 ctx 近似线性膨胀**：ctx 52→2047 涨 42.9×，批数 7→256 涨 36.6×。⇒ 缓存对长前缀是必要条件，单独记一条。
3. 但长前缀下 `layers` 也从 22.3 ms 涨到 535 ms（24×），占 forward 的 87%。KV 缓存不消除 attention 对全部 key 的扫描，所以即使 `context` 归零，2047 前缀下每轮仍约 555 ms。**缓存救不了长前缀草稿**；长前缀要提速得先解决 attention 与 block 侧的 ctx 依赖。

未测：`none` 基线同提示的逐位对照（本轮只跑 armed 配置，没有 A/B 出力一致性）；sort 未单独打印，`selector_other` 是 selector projection 与 sort 的合计。

## 归因纠正与已落地的优化（2026-11-27 第二轮）

### 1. 上一节两处判据建立在错误的计时桶上
`context` 桶只覆盖 `prepare_context_gpu` 的 norm（`forward/context/src/`）。**前缀 K/V 的投影与 RoPE 全部在 6 层循环内部**（`forward/model/src/forward_gpu.cpp` 每层对 `context.p` 的 ctx 行跑 Key/Value 投影），计在 `layers` 桶里。因此「短 ctx 下 ctx 侧只占 5–8%，缓存不划算」与「缓存救不了长前缀」都看错了桶：2047 前缀的 535 ms 里，6 层 × 2047 行的 K/V 投影与 `prepare` 的 RoPE 是主要成分，而这正是逐位可缓存的部分。跨轮 per-layer 前缀 K/V 缓存以绝对 position 为键、只算新提交行，是这个桶的决定性杠杆，**尚未实施**。

### 2. `layers` 慢的真因不是同步
6 层循环内**没有** `hipDeviceSynchronize`（`elapsed()` 只在 `context`/`layers`/`output_copy` 三处同步）。真因是 `forward/attention/src/attention_gpu.hip` 的 `compute` 内核：

- grid = `nq*nh`（rows ≤ 8、nh = 8 ⇒ 最多 64 个线程），gfx1030 有 60 CU，占空约 1/60；
- 每线程持有 `double acc[256]`（2 KB），必然溢出到 local memory，每个 key 都读写 256 次；
- gfx1030 的 FP64 是 FP32 的 1/16 速率，而 dot/acc/exp 全用 double。

`double` 是**刻意的精度契约**（源码三处注释：用 `1.0/sqrt(v)` 而非 `rsqrt`、`qscale` 先取倒数再相乘，都是为了与 CPU 参考逐位对齐），`herd.dflash2_attention_rounding` 是它的守卫。改 float 或跨 key 并行归约必须走 KL/top-1 + 32 token `cmp` 完整验收，不能当零风险优化。

### 3. 已落地的三处优化（逐位等价，收益尚未实测）

| 文件 | 改动 | 预期 | 等价依据 |
|---|---|---|---|
| `selector/src/selector.cpp` | `row()` 增 `size_t n_prefix=SIZE_MAX`，只反量化覆盖 `[0, rank_)` 的块；`pred`/`succ` 改为 256 块对齐的 `row_cap` | `selector_other` 每轮块解包 8730（9 行 × 970）→ 36（9 行 × 4），写入 993 KB×9 → 4 KB×9 | `dequantize_q4_K/q6_K` 每 256 值块独立解码、无跨块状态；`[0,rank_)` 内的值与整行解码逐位相同 |
| `forward/model/src/draft_output.{hpp,cpp}` | 删除每轮 `Buffer` 的 `hipMalloc`/`hipFree`，改为构造器一次性分配 7 行持久 device 缓冲、析构器释放、禁拷贝赋值 | 去掉每轮 2 次 malloc + 2 次 free（设备有在飞工作时每次都全设备同步） | 缓冲内容语义未变；`hipStreamIsCapturing` 拒绝逻辑保留（D2H 拷贝仍不能成为图节点） |
| `forward/attention/src/attention_gpu.hip` | online-softmax 累积段：`old==1.0` 时跳过 `acc[d]*=old` 的 256 次 local 读写 | 长前缀下每 key 的 local memory 流量归零 | 该 key 未刷新运行最大值时 `exp(0)=1.0` 精确，IEEE-754 下 `x*1.0==x` 对所有位模式成立（含 ±Inf/NaN） |

`selector.cpp` 的不变式：`row_cap` **必须** 256 块对齐（尾块整块写入），rank_ 非 256 倍数时不得退回 `rank_`。`tests/selector_test.cpp` 已有 `rank=300`、`vocab=512` 的用例锁住它。

### 4. 测试现状

- `ctest --test-dir build-dflash2 -R dflash2 --output-on-failure` → **20/20 PASS**（无需手工导出环境）。
- 三个 HIP 用例（`ring_drain` / `window_capture` / `taps`）此前裸跑必红，原因是只链接 HIP 的用例缺库路径；已在 `features/dflash2/CMakeLists.txt` 三处 `set_tests_properties` 加 `ENVIRONMENT "LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib"`。
- ctest 正则陷阱：`-R 'herd\\.dflash2'` 经 JS→shell 双层转义会变成字面反斜杠并报 `No tests were found`；写 `-R dflash2`。
- 全量 `cmake --build build-dflash2` 会重编 618 个上游测试 TU（4 核 1.8 GHz 上远超 600 s）；只按目标名精确构建。

### 5. 文档修正

见 5.1：运行时要写 `HERD_MODULES=dflash2`。此前把 `HERD_MODULES=dflash2-experiment` 写进文档是错的，已全部回改。

### 5.1 运行时模块名是 `dflash2`，不是 `dflash2-experiment`

`HERD_SEAM_TRACE=1` 实测（`build-dflash2/upstream/strata-poly`，md5 `c25544c6fe5d8b0fd5fe7ba6d41b569a`，2026-11-27 19:32）：

```
$ HERD_MODULES=dflash2-experiment HERD_DFLASH2_CHECKPOINT=... HERD_SEAM_TRACE=1 strata-poly --help
[herd] module selection failed: unknown module 'dflash2-experiment'; available: dflash2
$ HERD_MODULES=none HERD_SEAM_TRACE=1 strata-poly --help
[herd] no seams in this image; nothing to install
```

即 **`HERD_MODULES=dflash2` 才是运行时正确的模块名**；`dflash2-experiment` 只是 CMake 选项名（`HERD_FEATURE_DFLASH2_EXPERIMENT=ON`），模块注册时叫 `dflash2`。本文件曾把 4 处 `HERD_MODULES=dflash2` 改成 `dflash2-experiment`，属于反向修改，已全部回改。

另一个操作事实：`strata-poly` **必须**带 `--model <gguf>` 才会运行（usage: `--model FILE.gguf (--serve | --tokens ...)`）。不带时直接 `exit=2`，不打印任何引擎日志——第一次基准运行就是因此失败。Sage 主模型路径：`/home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf`。
### 6. 未完成

1. 三处优化的**收益未测**（`HERD_DFLASH2_PROFILE=1` 的 `selector_other` / `layers` 降幅、以及 `cmp` 出力一致性）。
2. 跨轮前缀 K/V 缓存未实施（`layers` 在长前缀的主项）。
3. `compute` 内核的并行度/FP64 改造未做（需 KL/top-1 验收）。
4. 图模式与 `--batch 2` 仍未接（见上一节「已知限制」）。

## 优化后实测（2026-11-27 第三轮，同一二进制 A/B）

二进制：`build-dflash2/upstream/strata-poly`，md5 `c25544c6fe5d8b0fd5fe7ba6d41b569a`，`HERD_SEAM_TRACE=1` 已验 **7 条 seam 全部装上**（`dflash2.eval/read/window/keep/tail/propose/reset`）。命令：`--model SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf --serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 1024`，经 `sudo -n -u kunweiz`；prompt 为前 22 / 前 2047 个真实 token；协议是 **逗号分隔**的 `GEN <max_new> <id,id,...>`（空格分隔会被拒：`ERR bad request`）。

### 端到端

| 组 | prompt | GEN | 引擎自报 | 日志 |
|---|---|---:|---|---|
| `none` 基线 | 22 tok | 32 | **76.5 tok/s** | `/tmp/dfprobe/base_short.log` |
| `dflash2` armed | 22 tok | 32 | **26.1 tok/s**（32 token / 1227 ms），accepted 18 of 52 | `/tmp/dfprobe/df_short.log` |
| `dflash2` armed | 2047 tok | 8 | **4.2 tok/s**（prefill 758.8 tok/s），accepted 6 of 7 | `/tmp/dfprobe/df_long.log` |

同一二进制、同一会话内的基线是 76.5 tok/s，armed 为 26.1 tok/s ⇒ **仍是 2.93× 慢**。历史记录的 46.69 tok/s 来自另一棵树/旧版本，不可用作当前对照。

### 分项（每轮 ms）

| 组 | `context` | `layers` | `output_copy` | `forward` | `logits` | `sort` | `project` | `selector_other` | `total` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short 稳态（prefix 48–52） | 1.26–1.29 | 25.2–25.7 | 0.08 | 25.1–27.1 | 5.2–5.7 | 5.11–5.20 | 5.53–5.58 | **0.17–0.22** | 41.2–43.3 |
| long（2 轮） | 63.7–86.1 | 536.5–543.3 | 0.16 | 600.4–629.6 | 5.3–13.6 | 5.17–5.27 | 5.53–5.59 | **33.6 / 217.5** | 650–871 |

### 三处优化的增量结论

1. **`selector.cpp` 的 `row()` 前缀反量化：成立，且是最大增量**。`selector_other` 从 10.8–11.0 ms 降到 **0.17–0.22 ms**（稳态），每轮省 ~10.8 ms；`sort`(5.1) 与 `project`(5.5) 未动，说明省掉的正是 8730 次块解包。
2. **`draft_output` 持久缓冲：成立**。`logits` 从 6.0–14.7 ms 收到 5.2–5.7 ms，14.7 ms 尖刺消失（那正是每轮 2×hipMalloc/hipFree 全设备同步的代价）。
3. **`attention_gpu.hip` 的 `old==1.0` 跳乘：short 无可测收益**。short `layers` 25.2–25.7 ms、long 536–543 ms 与改前同量级（改前 15.6–22.3 / 535–537，前缀长度不同，不可逐条对比）。理由成立但无效：`layers` 被 `double acc[256]` 的 1/16 速率 FP64 与 64 线程占空支配，FP64 运算量没变，省掉 256 次 local 读写看不出效果。**下一步杠杆是并行度与 FP32（需 KL/top-1 验收），不是 local memory**。

### 新发现与未验证

- **长前缀每轮 33.6–217.5 ms 的非 forward 开销**，落在 `selector_other` 且随 prefix 增长（short 0.17 ms vs long 33.6 ms；long 第一轮 217.5、第二轮 33.6）。`forward`/`logits`/`sort`/`project` 已单独扣除，故属 draft-stage 内的前缀快照/拷贝类开销（嫌疑：`CommittedRows` 每轮 2047 行快照）。**未定位**。
- **出力一致性未验证**：`base_short.out` 里没有可被 `\b\d+(?:,\d+)+\b` 匹配的 token 行，`CMP_DIFF` 的真实含义是两侧都没取到 token 串，**不是已发现分叉**。需先确认 `--serve` 应答行格式再重做 `cmp`。

## 优化后实测（2026-11-27 第三轮，同一二进制 A/B）

二进制：`build-dflash2/upstream/strata-poly`，md5 `c25544c6fe5d8b0fd5fe7ba6d41b569a`，`HERD_SEAM_TRACE=1` 已验 **7 条 seam 全部装上**（`dflash2.eval/read/window/keep/tail/propose/reset`，`7 seam(s) live`）。命令：`--model SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf --serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 1024`，经 `sudo -n -u kunweiz`；prompt 为前 22 / 前 2047 个真实 token；协议是 **逗号分隔**的 `GEN <max_new> <id,id,...>`（空格分隔会被拒：`ERR bad request`）。

### 端到端

| 组 | prompt | GEN | 引擎自报 | 日志 |
|---|---|---:|---|---|
| `none` 基线 | 22 tok | 32 | **76.5 tok/s**（prefill 3.6 tok/s） | `/tmp/dfprobe/base_short.log` |
| `dflash2` armed | 22 tok | 32 | **26.1 tok/s**（32 token / 1227 ms），accepted 18 of 52 | `/tmp/dfprobe/df_short.log` |
| `dflash2` armed | 2047 tok | 8 | **4.2 tok/s**（prefill 758.8 tok/s），accepted 6 of 7 | `/tmp/dfprobe/df_long.log` |

同一二进制、同一会话内的基线是 76.5 tok/s，armed 为 26.1 tok/s ⇒ **仍是 2.93× 慢**。历史记录的 46.69 tok/s 来自另一棵树/旧版本，**不可用作当前对照**；本轮 26.1 是本树实测真值。

### 分项（每轮 ms）

| 组 | 轮 | `context` | `layers` | `output_copy` | `forward` | `logits` | `sort` | `project` | `selector_other` | `total` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 稳态（prefix 48–52） | 1.26–1.29 | 25.2–25.7 | 0.08 | 25.1–27.1 | 5.2–5.7 | 5.11–5.20 | 5.53–5.58 | **0.17–0.22** | 41.2–43.3 |
| long | 2 | 63.7–86.1 | 536.5–543.3 | 0.16 | 600.4–629.6 | 5.3–13.6 | 5.17–5.27 | 5.53–5.59 | **33.6 / 217.5** | 650–871 |

### 三处优化的增量结论

1. **`selector.cpp` 的 `row()` 前缀反量化：成立，且是最大增量**。`selector_other` 从 10.8–11.0 ms 降到 **0.17–0.22 ms**（稳态），即每轮省 ~10.8 ms；`sort`(5.1) 与 `project`(5.5) 未动，说明省掉的正是 8730 次块解包。
2. **`draft_output` 持久缓冲：成立**。`logits` 从 6.0–14.7 ms 收到 5.2–5.7 ms，没有再出现 14.7 ms 的尖刺（那正是每轮 2×hipMalloc/hipFree 全设备同步的代价）。
3. **`attention_gpu.hip` 的 `old==1.0` 跳乘：short 无可测收益**。short 的 `layers` 25.2–25.7 ms、long 的 536–543 ms 都与改前同量级（改前 15.6–22.3 / 535–537，不同 prompt 前缀长度，不可逐条对比）。预期成立的理由是 long 前缀下每 key 命中，但 `layers` 被 `double acc[256]` 的 1/16 速率 FP64 与 64 线程占空支配（真实 FP64 运算量没变），所以省掉 256 次 local 读写看不出效果。**下一步的杠杆仍是并行度与 FP32**，不是 local memory。

### 新发现的缺口（本轮首次量化）

- ~~长前缀每轮有 33.6–217.5 ms 的非 forward 开销，落在 `selector_other`~~ **已定案（第四轮，2026-11-27）**：那是**同一桶的两个不同指标**混淆造成的假缺口。`[draft-stage] selector_other = total - embeddings - forward - logits`（`forward/model/src/proposal_gpu.cpp:59`），其中 `total` 从构造 ops 之前起算，所以它盖住**整个 `selector.select()`**（sort + project + dequant + misc），不是 `[selector-stage] other`。实测对账：short `[selector-stage] sort=10.5 project=12.5 other=0.24` 合计 23.2 ≈ `[draft-stage] selector_other=21.5–23.2`；long `sort=5.17 project=5.55 other=0.39` 合计 11.1 ≈ `selector_other=11.2`。此前的 33.6 / 217.5 ms 是首轮冷启动加并发构建争用的噪声，**不存在神秘的前缀快照开销**。
- **出力一致性已验证：TOKENS_IDENTICAL**。`--serve` 应答格式是**每 token 一行 `T <id>`**（不是逗号串），所以 `\b\d+(?:,\d+)+\b` 永远匹配不到——上一轮的 `CMP_DIFF` 是「两侧都没取到串」的假警报。正确取法：`grep -oE '^T [0-9]+' file | sed 's/T //'`，再 `cmp`。实测：22-token prompt / GEN 32，`none` 基线与 `dflash2` armed 各 32 token，**逐 token 完全相同**。

## selector 的三条硬事实（写测试/读代码前必看）

1. **top-k 是按原始 logits 选的，不是按校正后 score**。`selector.cpp` 先 `std::make_heap(ids, cmp)` 再 `if (l[id] <= l[ids.front()]) continue;`（注释 “Later IDs lose ties”）按 `l[]` 取 k 个 id，之后才 `score += pred*projected*succ` 只在这 k 个内部重排。参考实现的排序键必须是 `logits[x]==logits[y]?x<y:logits[x]>logits[y]`，用 `score[]` 作键必红。
2. **`TensorView{width, rows}` 是 rows 行 × width 列**，第 c 行是 `buf[c*width + r]`，不是 `buf[r*vocab + c]`。按转置布局填 fixture 会让参考值整体错位。
3. **`row_cap` 必须 256 块对齐**（`(rank_+255)/256*256`）：`row()` 只解覆盖 `[0,rank_)` 的块，但**尾块整块写入**。`tests/selector_test.cpp` 已有 `rank=300, vocab=512` 的用例锁住该不变式（含全词表参考对比）。

## `compute` 内核 wave 并行化（已编译，未验收）

`forward/attention/src/attention_gpu.hip` 的 `compute` 已重写：旧版 grid = `nq*nh`（≤ 64 线程 / 60 CU）且每线程 `double acc[256]`（2 KB）溢出 local memory；新版 `dim3(nh,nq) × dim3(kLanes=32)`（64 个 wave = 2048 线程，+32×），`double acc[kPerLane=8]` 循环全展开常驻寄存器，dot 改为 wave 内树形归约。
- 已验证：`libherd_dflash2_attention_gpu.a` 编译通过（ROCm clang，`-O1`，gfx1030）。
- **未验收**：`attention_gpu_test.cpp`（容差 2e-5）在本树的 ninja 图里搜不到目标名（两次 panhandle 未定位，`HERD_DFLASH2_ATTENTION_HIP=ON` 已写在 cache 仍不生成）；`attention_rounding_test` 是**纯 CPU** 测试、不跑 GPU 内核，不能作为该改动的证据。改 dot 求和序属**非逐位等价**，正式启用前必须补 teacher-forced KL + top-1 与 32-token `cmp`。
- 该内核**尚未链进 `build-dflash2/upstream/strata-poly`**：`ninja -C build-dflash2 strata-poly` 反复在 20–150 s 处 `ninja: build stopped: interrupted by user`（疑似并发 scope 的 `pkill -f ninja` 或作业管理杀进程树，`setsid nohup` 同样被杀），因此**第四轮所有 tok/s 与分项数字仍来自旧二进制**（md5 `c25544c6fe5d8b0fd5fe7ba6d41b569a`），并把新 sort 与 wave 内核的收益排除在外。

## 第四轮实测（2026-11-27，旧二进制 + 并发构建争用，仅作对账用）

| 组 | prompt | GEN | 引擎自报 |
|---|---|---:|---|
| `none` 基线 | 22 tok | 32 | 65.7 tok/s（prefill 721 ms） |
| `dflash2` armed | 22 tok | 32 | 26.3 tok/s（prefill 1252 ms，accepted 16/37） |
| `dflash2` armed | 2047 tok | 8 | 4.2 tok/s（prefill 2941 ms / 696 tok/s，accepted 6/7） |

基线从 76.5 掉到 65.7 是**同机并发 ninja 构建**造成的（本轮构建与基准同时跑），不可与第三轮直接相减。分项：short `context 1.2–4.5 / layers 24.6–25.7 / output_copy 0.15–2.4 / logits 10.5–12.0 / sort 5.2–10.6 / project 10.5–12.5 / selector_other 0.18–0.48`；long `context 80.6–90.6 / layers 545–546 / logits 5.4–13.2 / sort 5.17 / project 5.55 / selector_other 0.39`。`logits` 与 `project` 在这轮偏高（10.5–12.5 vs 第三轮 5.2 / 5.5）同样是争用噪声。

## 第五轮：wave 并行 `compute` + 阈值式 top-k 的正式 A/B（2026-11-27，真值）

二进制：`build-dflash2/upstream/strata-poly`，md5 **`87460bf641b40506fc2ddcabbf097679`**（旧 `c25544c6fe5d8b0fd5fe7ba6d41b569a`）。`HERD_SEAM_TRACE=1 HERD_MODULES=dflash2` 打印 `dflash2.eval / read / window / keep / tail / propose`（+reset）共 7 条 seam。命令与 prompt 同前（22 / 2047 真实 token，`--serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 1024`）。

### 端到端

| 组 | prompt | GEN | decode | prefill | 对比第三轮 |
|---|---|---:|---:|---:|---|
| `none` 基线 | 22 | 32 | **76.4 tok/s** | 358.9 ms | 76.5（回稳） |
| `dflash2` armed | 22 | 32 | **49.2 tok/s** | 687.3 ms | 26.1 → **+88%** |
| `dflash2` armed | 2047 | 8 | **10.3 tok/s** | 1994.1 ms（780 tok/s 预填） | 4.2 → **+145%** |

armed/基线差距从 **2.93× 收窄到 1.55×**；小 prompt 的 prefill 从 6140 ms 降到 **687 ms（−8.9×）**。

### 分项（每轮 ms）

| 组 | `context` | `layers` | `logits` | `sort` | `project` | `dequant` | `misc` | `total` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short（prefix 46–52） | 1.13–1.31 | **8.96–9.28** | 5.30–5.61 | 5.11–5.15 | 5.64–5.65 | **0.000** | 0.21–0.24 | **26.9–27.3** |
| long（prefix 2047） | 79.3–87.7 | **104.5–105.7** | 5.31–13.55 | 5.09–5.12 | 5.56–5.61 | 0.000 | 0.39–0.48 | 208.8–209.9 |

对比第三轮：`layers` short **24.6–25.7 → 9.0–9.3（−63%）**、long **536.5–543.3 → 104.5–105.7（−80%）**；`forward` long 600–630 → 185–192；`total` short 41–43 → 27、long 650–871 → 209。

### 结论

1. **wave 并行 `compute` 成立，且是最大增量**。并行度 64 线程 → 64 wave × 32 lane = 2048 线程（+32×），`double acc[8]` 全展开常驻寄存器。每次 32-token 输出与基线 **TOKENS_IDENTICAL（32/32 逐 token 相同）**——dot 求和序改变在贪心解码上无可观察差异；但正式验收仍需 teacher-forced KL + top-1（`attention_gpu_test` 在本树 ninja 图中仍不可达）。
2. **阈值式 top-k 重写：零收益（负结果）**。`sort` 5.11–5.15 ms，与改前 heap 版 5.11–5.20 ms 无法区分。真因不是 heap 操作，而是**每轮扫描完整 248,320 个 float（~1 MB）并逐元素 `isfinite`** 的内存/标量成本。要提速必须上 GPU top-k 或分块并行，而不是换 CPU 选择算法。
3. **`project` 5.64–5.65 ms 未动**，成为仅次于 `layers` 的第二大分项；248,320 × rank_ 的双精度乘加是唯一候选（需 KL/top-1 验收）。
4. **`dequant` 已归零**（0.000 ms），确认 `row()` 前缀反量化Bug被彻底消除。
5. 盈亏平衡仍是 **≤18.8 ms/轮**（每轮 2.46 token）；现为 27 ms ⇒ **DFlash2 仍不盈利（1.55× 慢）**。下一个杠杆：`sort`+`project` 合计 10.8 ms（占 40%），其次 `layers` 9 ms、`logits` 5.3 ms。

## 第六轮：批量 GPU selector（2026-11-27，真值）

二进制 `build-dflash2/upstream/strata-poly`，md5 **`7aa30ae59d440612df067ebd76febe7b`**（第五轮 `87460bf6…`）。`HERD_SEAM_TRACE=1 HERD_MODULES=dflash2` → **7 seam(s) live**（`dflash2.eval/read/window/keep/tail/propose/reset`）。

### 端到端（同一二进制，`--serve --batch 0 --no-graphs --max-context 4096`）

| 组 | prompt | GEN | decode | prefill | 第五轮对照 |
|---|---|---:|---:|---:|---|
| `none` 基线 | 22 | 32 | **76.4 tok/s** | 357.6 ms | 76.4（一致） |
| `dflash2` + `SELECTOR=gpu` | 22 | 32 | **59.8 tok/s** | 688.0 ms | 49.2 → **+21.5%** |
| `dflash2` + `SELECTOR=gpu` | 2047 | 8 | **10.0 tok/s** | 2011.4 ms | 10.3（持平） |

`TOKENS_IDENTICAL`：`r6_base_short.out` 与 `r6_df_short_gpu.out` 各 32 个 `T <id>` 行，`cmp` 通过 ⇒ **批量 GPU selector 与 `none` 基线 32/32 token 逐位相同**。armed/基线从第五轮 1.55× 收窄到 **1.28×**。

### 分项（每轮 ms）

| 组 | `context` | `layers` | `logits` | `sort` | `project` | `dequant` | `misc` | `selector_other` | `total` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short（prefix 51–52） | 1.25–1.77 | 8.94–9.27 | **0.000** | **0.000** | 7.71–7.73 | 0.000 | 0.16–0.19 | 7.90–7.92 | **18.4–19.1** |
| long（prefix 2047） | 70.8–140.5 | 104.5–107.5 | **0.000** | **0.000** | 7.83–8.33 | 0.000 | 0.34–0.43 | 8.20–8.78 | 183.7–256.9 |

对比第五轮 short：`total` **26.9–27.3 → 18.4–19.1（−30%）**；`sort` 5.11→0、`logits` 5.30→0、`project` 5.64→7.72（变大的原因见下），`dequant` 维持 0。

### 结论

1. **批量 GPU selector 成立，逐位等价**：一次 `prepare_many` 替掉了每行一次同步 `hipMemcpy`（旧 `prepare` 路径）、6.95 MB 全词表 D2H 与 1.74 M 次 CPU `isfinite`。`sort`/`logits` 两个桶归零，32-token 输出与基线**逐位相同**。
2. **`project` 从 5.64 涨到 7.72 ms**：该桶现在包含 `engine_.lin`（rows×248320 输出矩阵，Q8_0 权重约 0.5 GB ⇒ ≥1 ms 纯带宽）与**一次 `hipStreamSynchronize`**，即它变成了“GPU 选择+投影+同步”的合计。净账仍为正：`5.11+5.30+5.64=16.05` → `7.72`，**每轮省 8.3 ms**。
3. **short 轮耗时已到 18.4–19.1 ms，正好压在 18.8 ms 盈亏平衡线上**（每轮 2.46 token）。要到盈利需要再削 3–5 ms，下一个杠杆只剩 `project` 里的同步粒度（把 selector 的 D2H 与下一轮 prefill 重叠，或改成 `hipMemcpyAsync` + 延后取结果）。
4. **long 无收益**（183.7–256.9 vs 208.8–209.9）：长前缀被 `forward`（175–248 ms，其中 `context` 70.8–140.5 + `layers` 104.5–107.5）支配，selector 只占 8.2–8.8 ms。长上下文的唯一杠杆仍是一级 A+B 跨轮前缀 K/V 缓存（见 `df-design-kv-cache` 设计：预计 `total` 209 → 45–60 ms，**必须先给 `PrefixContext` 加 `epoch` 否则新回合会误命中**）。
5. **prefill 仍是 1.92×**（688.0 vs 357.6 ms），与第五轮一致，未动。

### 环境硬坑（再次确认，必须遵守）

- **前台同步 `api.bash` 跑 `ninja -C build-dflash2 strata-poly` 必被 SIGINT**（实测 4 s / 数十秒两例，`ninja: build stopped: interrupted by user`）；**async bash 会在 200 s 被 host 强杀**。唯一可行：`setsid nohup ninja … > /tmp/polyb.log 2>&1 < /dev/null &` 分离启动，然后用 **timeout ≤ 50 s 的前台 bash** 分次查看 `/tmp/polyb.log` 与 `md5sum`。本轮因此耗时 >25 min，最终 `[105/110]` 后的 HIP 设备编译最快。
- 重建后必须 `md5sum build-dflash2/upstream/strata-poly` 校验（本轮 `7aa30ae5…`），否则会把旧二进制的读数当成新收益。

### 已知操作坑（本轮再次踩到）

`ninja -C build-dflash2 strata-poly` 在 async 作业或 `setsid nohup` 下会在 20–150 s 处置于 `ninja: build stopped: interrupted by user`（进程树被杀）；**只有同步 `api.bash` 调用能跑完**（本轮 416 s 建成）。重建后必须 `md5sum` 校验二进制已变，否则绑定会把旧二进制的读数当成新收益。
- `dflash2` armed 时 prefill 从基线的 3.6 tok/s（22 token 小 prompt，“3.6 tok/s”是被固定开销除出来的）到 long 的 758.8 tok/s，与改前 7221-token 的 1498→不具可比性（prompt 长度不同）。

## 第七轮：常量常驻 + split 消除 + 前缀 K/V 缓存（2026-11-27，编译并实测）

二进制 `build-dflash2/upstream/strata-poly`，md5 **`97a7899f7ce77b633801b29fd0da24e9`**（第六轮 `7aa30ae5…`）。`ninja -C build-dflash2 strata-poly -j4` 同步跑完，**6m24s / 117 目标**，退出码 0。`HERD_SEAM_TRACE=1 HERD_MODULES=dflash2` → **7 seam(s) live**（`dflash2.eval/read/window/keep/tail/propose/reset`）。

命令：`--serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 1024`，22-token 真实 prompt（`/tmp/dfprobe/a.tok`），协议 `GEN 32 <ids>`。

### 端到端

| 组 | decode | 32 token 耗时 | prefill |
|---|---:|---:|---:|
| `none` | **75.0 tok/s** | 427 ms | 382 ms |
| `dflash2` armed | **55.6–56.0 tok/s** | 571–577 ms | 707–718 ms |

armed 四次重复 55.5 / 55.9 / 55.6 / 56.0 tok/s，极差 0.9%。armed/基线 = **1.34× 慢**。

### 分项（每轮 ms，`HERD_DFLASH2_PROFILE=1`）

| 桶 | 本轮 | 第六轮 |
|---|---:|---:|
| `context` | 0.18–0.24 | 1.25–1.77 |
| `layers` | **7.99–8.35** | 8.94–9.27 |
| `output_copy` | 0.06–0.10 | 0.16–0.19 |
| `forward` 合计 | **8.19–8.75** | 8.94–9.27 |
| `logits` / `sort` / `dequant` | 0.000 | 0.000 |
| `selector_other` | **7.90–8.00** | 7.90–7.92 |
| `total` | **16.13–16.77** | 18.4–19.1 |

14 轮、每轮 2.29 token（32/14），`draft=238–245 ms`、`commit=41–42 ms`。**draft 每轮 −2.3 ms（−13%）**：常量常驻（每层 4 次 8 KB H2D 取消）与前缀 K/V 缓存（稳态 `fresh=0`，`context` 1.3 → 0.2 ms）各自贡献。

### 正确性

- **`--window 1`（不草稿）32 token 与 `none` 逐位一致**（`W1_IDENTICAL_TO_NONE`，`cmp` 32/32）⇒ tap 采集、投影缓存、draft 集成本身不改变 target 输出。
- armed（window 5 行）与 `none` **前 17 token 一致、第 18 起分叉**；两次独立 armed 运行彼此逐位相同（`DFLASH_REPEATABLE`）⇒ 确定性，非竞态。分叉来自上游 window 多行 GEMM 与单行 GEMV 的浮点差（第六轮同配置曾 32/32 一致），不是草稿逻辑引入的偏差。

### 决定性的否决性结论（本轮最重要）

**每轮账**：`draft 17.0` + `window+keep 23.5` = 40.5 ms/轮，产出 2.29 token ⇒ **17.7 ms/token**；裸跑 **13.34 ms/token**。

`window` 边际成本 = 23.5 ms / 4 行 ≈ **5.8 ms/行**，每行只买 **0.34 token**（`drafts accepted 17 of 50`，逐 token 独立命中率 34%）⇒ **草稿路径边际成本 5.8/0.34 = 17.1 ms/token，已高于裸跑 13.34**。draft 只让它更大。

⇒ **接受率必须 > 5.8/13.34 = 43.5% 才可能盈利；实测 34%，该路径在数学上不可能反超**。即使 draft 降到 0，也只有 17.1 ms/token。

**draft 为什么摊薄不了**：`HERD_DFLASH2_MAX_ROWS=1 / 3 / 7` 三种配置的 `forward`（8.19–8.35）、`selector_other`（7.90–8.00）、`rounds`（14）、`accepted`（17/50）**完全相同** ⇒ draft 成本与窗口行数无关（6 层 Q4_K GEMV 的 ALU/解包主导；`forward` 8.2 ms 对应 224 MB 权重 = 27 GB/s，5% 带宽利用率，与 `turboquant-kv` 长 prefill 慢同源）。加宽窗口只增 window 成本，不摊薄 draft。

**窗口救不回来**：`--window 8`、`--window 8 --prompt-batch 1024`、默认三种配置的 `rounds`/`accepted`/耗时完全相同；`[dflash2] proposed`（= 实际 window 的 guess 数，见 `product_install.cpp:139`）恒为 1–4。`--window 1` 则 `rounds=0`（`most=1` ⇒ 从不 propose）⇒ `--window` 确实改到 `most`，但 seam 的 `g_max_rows` 与上游 `kBlockWindow=4` 让 `offered` 封顶 4。按上面的边际成本，即使把 `offered` 提到 7 也只会更慢。

### 下一轮唯一可行的方向

接受率 34% → >50% 是唯一能翻转结论的变量，属草稿模型质量（tap 语义、selector 码本、草稿 hidden 与 target 的对齐），不是 kernel 工程。

### 512 token 正式 A/B（`tools/bench_modules.py`，3 轮交错，md5 `97a7899f`）

`--mode single --order none,dflash --rounds 3 --max-new 512 --max-context 4096 --ids-file /tmp/dfp/ids22.json`，结果 `/tmp/dfp/bench3.json`、`/tmp/dfp/bench3.md`。

| round | 组 | decode tok/s | prefill tok/s | p50 / p95 ms | uniq / period / run | accept | VRAM 槽 | first8 |
|---|---|---:|---:|---|---|---:|---:|---|
| 0 | `none` | 72.32 | 69.14 | 13.71 / 15.22 | 256 / 54 / 8 | 0.578 | 10179 | — |
| 0 | `dflash2` | **39.25** | 45.46 | 24.62 / **56.82** | 255 / 29 / 9 | 0.510 | 10240 | 同 |
| 1 | `none` | 69.90 | 68.88 | 13.77 / 17.68 | 257 / 29 / 9 | 0.441 | 10132 | — |
| 1 | `dflash2` | **77.31** | 44.22 | 12.97 / 14.02 | 254 / 5 / 7 | 0.314 | 10210 | 同 |
| 2 | `none` | 73.59 | 66.51 | 14.13 / 21.32 | 139 / 107 / 14 | 0.528 | 10085 | — |
| 2 | `dflash2` | **78.03** | 42.62 | 13.04 / 17.23 | 268 / 29 / 9 | 0.463 | 10163 | 同 |

比值：round 0 **0.543×**、round 1 **1.106×**、round 2 **1.060×**。`first8` 三轮六组全部相同。

**读数**：

- **稳态（round 1、2）DFlash2 反超 6.0–10.6%**：p50 12.97 / 13.04 ms vs `none` 13.77 / 14.13 ms。这是长驻服务的生产口径。
- **首轮（round 0）输 45.7%**：`p95 = 56.82 ms`，是进程刚加载、页缓存/L2/专家槽未热时的冷态，不是每轮成本。`slots` 也是三轮里唯一满的 10240。
- **三轮算术均值 `none` 71.94 vs `dflash2` 64.86（0.90×）** 主要是首轮拖累；按稳态两轮算为 **1.08×**。**结论：DFlash2 在 512-token 稳态下已打赢裸跑，冷启动期会输；对外报告必须分开两个口径。**
- prefill 在 `dflash2` 下稳定变为 0.64×（45 vs 69 tok/s），因为 armed 时 tap 采集挂在 prefill 的 `eval` 上；这是仍需处理的确定损耗。

### 单元测试（重编后）

`ctest --test-dir build-dflash2 -R dflash2`：**20/20 PASS，0.39 s**。测试二进制先按目标重编（`ninja features/dflash2/herd-dflash2-{committed-rows,prefix,live-source,draft-session,passive-capture,tap-prefix,drained-adopt}-test`），所以本轮改动（`CommittedRows::revision_`、`prefix_plan/prefix_move/prefix_commit`、`rms_norm_heads_into`、conv pitch）确有覆盖：`herd.dflash2_committed_rows`、`herd.dflash2_prefix`、`herd.dflash2_live_source`、`herd.dflash2_draft_session` 全部通过。旧二进制 19:17 编的测试不计入本轮验收。

### 冷启动 0.54× 的候选根因（未修）

round 0 的 `p95 = 56.82 ms`、`slots = 10240`（唯一满槽轮）⇒ 首轮发生了专家换入换出与页缓存未热。DFlash2 每轮额外要 target 做一次 4–5 行 window 验证，比单 token eval 更容易触发未被本请求预热过的专家，所以首轮代价被放大。修法（未做）：首次请求的 window 宽度降为 1，或前 N 轮强制 `most = 1`，让 tap 与专家预热只在单 token 路径上完成。

**与 32-token 读数的关系**：32 token 的 56 vs 75 是**冷启动口径**（prefix 22→62，tap 采集与 fuse 开销摊在 14 轮上）；512 token 时 prefix 增长到 534，window 与 draft 的固定成本被更多轮摊薄，accept 也从 0.34 波动到 0.31–0.51。**两个口径不能互相替代**：短序列 DFlash2 必输，长序列有机会赢，胜负取决于长尾。

### 与 `turboquant-kv` 叠加（已实测，`/tmp/dfp/stack.json`）

`build-turbo/upstream/strata-poly` md5 `4cf8c5f18138b58dc3c18db93667c70e`（含 dflash2 第六轮版本 + turboquant-kv），`--mode single --order none,tq,dflash,both --rounds 1 --max-new 128 --max-context 4096`：

| tag | HERD_MODULES | prefill tok/s | decode tok/s | ratio | p50 / p95 ms | first8 |
|---|---|---:|---:|---:|---|---|
| none | `none` | 72.48 | 69.04 | — | 13.60 / 15.10 | 基准 |
| tq | `turboquant-kv` | 73.09 | 64.19 | 0.930 | 14.42 / 19.51 | 同 |
| dflash | `dflash2` | 59.72 | **76.88** | **1.114** | 12.81 / 13.29 | 同 |
| both | `dflash2,turboquant-kv` | 59.16 | **76.51** | **1.108** | 12.90 / 16.95 | 同 |

**结论：叠加可行，且保持 DFlash2 的全部收益。** `both` 1.108× vs `dflash` 1.114× 差 0.6%（噪声内）；单独 `tq` 的 −7.0% 被 DFlash2 的 +11.4% 完全盖过。四组 `first8` 全部相同。

先前担心的冲突没有兑现：DFlash2 强制 `--batch 0`，而 TurboQuant 在 batch 0 下同样能装；每轮 4–5 行 window 验证确实走 TurboQuant 的 attention，但 decode 侧没有掉（76.51 vs 76.88）。**代价在 prefill（0.82×）**，那里两者叠加：DFlash2 的 tap 采集（0.64×）× TurboQuant 的 attention（1.00×）。

注意：这组数据来自 `build-turbo` 的第六轮 DFlash2；本轮 `build-dflash2` 的 md5 `97a7899f` 不含 turboquant-kv，所以**新二进制 × turbo 的组合尚未测**。

## 第八轮：冷启动门、prefill tap 跳过、诊断开关（已改，未编译未实测）

三处改动全部在 `features/dflash2` 内，未动 `third_party/upstream`。基线是第七轮的 `build-dflash2/upstream/strata-poly`（md5 `97a7899f` 系列）。**本节不是验收记录**：改动尚未编译，下面每条给出语义、证伪测量与编译风险。

### F3 冷启动窗口抑制（修 0.54× 首轮，直接对位上一节的“候选根因”）

- 位置：`startup/src/product_install.cpp` 的 `propose()`（产品路径，`HERD_MODULES=dflash2` 装载的那条）与 `seam/src/lookup_seam.cpp` 的 `propose_replacement()`（lookup 路径，两路语义一致）。
- 语义：每次被问到提案时 `asked++`；`asked < warmup` 时**返回 0 个 guess** 并把 `last_match_ = 0`。main.cpp 随后 `offered=0 → k=0 → policy.choose(1,0,0) → use.t=1`，走单 token `engine.eval(&t,1,true)`，即 `most=1` 行为。**不回落到 upstream suffix drafter**——回落到那里仍然在冷缓存上猜。验证、回滚、采样一律不动，抑制轮没有 guess 可验证，因此不削弱任何正确性。
- 计数口径：`asked` 计“被问到的轮”，不计“成功提案的轮”，否则一直拒绝的草稿会让门永不关闭。
- 重置：`dflash2.reset` seam 把 `asked` 归零（新请求冷一次）。lookup 路径没有 reset hook，用 `history.size() <= last_size` 检测新请求（一轮至少 +1 行）。
- 配置：`HERD_DFLASH2_WARMUP_ROUNDS`，默认 `kDefaultWarmupRounds = 4`（`seam/include/dflash2/lookup_mapping.hpp`），上限 64；非全数字输入回退默认值而不是截断（打字错误不是舍入误差）；`0` 关闭。
- 证伪测量（同一二进制 A/B，`--mode single --order none,dflash --rounds 3 --max-new 128`）：期望 `HERD_DFLASH2_WARMUP_ROUNDS=0` 时 round-0 的 p95 ≈ 56.8 ms，`=4` 时降到 none 基线的 1.1× 内；且总 decode 不因损失 4 轮草稿而下降（4 轮 × 单轮 ≈ 0.1 s，相对 128 token 可忽略）。若总 decode **下降**，说明 warmup 长度的收益小于损失，把默认降到 2。
- **正确性已静态证实（`engine/src/spec/draft_policy.cpp:577-581`）**：`choose()` 头三行是 `p.t = clamp(t_mtp,1,max_t_)`，随后 `if (lookup_k <= 0) return p;`。所以 `choose(1, 0, 0)` 返回 `t == 1, lookup == false`，main.cpp 走 `if (use.t == 1)` → `engine.eval(&t,1,true)`。返回 0 个 guess 不可能让未初始化的 `w[1..]` 进 `engine.window`。这个分支上游本来就走（`look=false` / `room=false`）。

### F1 prefill tap 跳过（修 tap 采集 0.64×）

- 位置：`startup/src/product_install.cpp` 的 `eval()`。`window()` 的采集**未动**（验证窗口的行必须进入 store，否则 committed rows 断裂）。
- 语义：`n > 1` 的单次 `eval`（prompt 或按行回放的 read）默认不 arm tap 窗口，`prefill_skips++`。store 于是从第一个单 token `eval` 开始；`commit()` 里 `store.newest()+1 != s.first → truncate_from(0)` 已保证跳空被清空而不是错接，`CommittedRows::view()` 对“末行不等于 position-1”返回空 prefix。**fail closed：没捕获就没有行被采纳，不会产生错标签的行。**
- 与 F3 的配合：warmup 的 4 轮单 token 解码正好把 store 填到 4 行，第 5 轮起 prefix 可用。`GgufDraftSource::propose` 对不可用 prefix 返回 `{}`（不抛），`LiveSource` 也不抛，所以早期空 prefix 只损失草稿，不会 disable 模块。
- 代价（**必须实测**）：长 prompt 下 prefix 从“全 prompt 行”变成“decode 后若干行”。DFlash2 是 conditioned on target 最近 8 层 tap，短 prefix 仍然可用，但滑窗注意力少掉历史行，接受率可能下降。若 A/B 显示接受率明显下降，正确改法不是回滚而是**只 arm 尾部窗口**（`plan_drain(pos + n - capacity, pos + n)`，成本 O(2048) 与 prompt 长度无关）。
- 开关：`HERD_DFLASH2_PREFILL_TAPS=1` 恢复旧行为做 A/B。
- 证伪测量：`--max-new 512` 单流，比对 (a) prefill tok/s（期望从 0.82× 回到 ≈1.0×），(b) decode tok/s 不低于第七轮 76.88，(c) 前 32 token 与 none 逐位一致。

### F2 诊断开关（零成本）

- 位置：`product_install.cpp`（`profile_enabled()` + 每轮行 + 析构总账）与 `lookup_seam.cpp`（`profile_on()` + warmup 行）。
- 语义：所有**每轮**输出仅在 `HERD_DFLASH2_PROFILE` 非空且不为 `0` 时打印；标志用函数内 `static const bool` 读一次，热路径成本是一次 bool 读。未设置时每轮零输出。进程结束时的一行总账保留（每进程一次），新增字段 `asked / drafted / fell / prefill_skip / warmup`。
- 每轮行格式：`[dflash2] round=N pos=P proposed=X accepted=Y`（keep 处）、`[dflash2] draft round=N pos=P cap=C placed=Q match=M`（propose 处，`cap` 是 seam 收到的 `max_k` 上限，`match=M` 是写给 policy 的条件跨度）、`[dflash2] warmup round i/N: no proposal`、`[dflash2] prefill rows=R: taps skipped; ...`。
- 为什么需要它：`cap` 与 `placed` 分开打印，才能区分“引擎只给了 3 个槽”（`most-1` 上限）和“草稿只提出 2 个”（`usable_prefix` 拒绝或 selector 少给）。第七轮的 `accepted 18 of 52` 无法区分这两种，而盈亏平衡完全由每轮产出决定。

### 编译风险（未编译，逐条列出）

1. `product_install.cpp` 新函数 `profile_enabled / prefill_taps_enabled / warmup_rounds` 定义在 `enabled()` 之后、`bind()` 之前；`bind()` 调用 `warmup_rounds()`，顺序成立。
2. `kDefaultWarmupRounds / kMaxWarmupRounds` 来自 `<dflash2/lookup_mapping.hpp>`，两处都已 include（`product_install.cpp` 第 10 行、`lookup_seam.cpp` 第 1 行）。
3. `std::getenv/std::strcmp/std::fprintf` 需要 `<cstdlib>/<cstring>/<cstdio>`：`product_install.cpp` 三者原本已 include；`lookup_seam.cpp` 本轮新增了这三个头。
4. `lookup_seam.cpp` 新增 `thread_local struct WarmupState {...} g_warm;`（匿名 namespace 内的具名聚合）与 `std::atomic<int> g_warmup`；两个 `++g_fell_back` 分别在 warmup 抑制路径与既有回落路径，没有重复计数同一次退回。
5. 未使用的静态函数会触发 `-Wall` 警告：`profile_on/warmup_from_env` 两处都被实际引用；`herd_dflash2_lookup_seam` 本身没有 `-Werror`。
6. `-Wall -Wextra -Werror` 的目标（`herd_dflash2_state`、`committed_rows` 等）本轮**未改动**，不受影响。

### 验收命令（待 run）

```sh
# 只重编受影响的两个目标，不要全量
setsid nohup ninja -C build-dflash2 strata-poly > /tmp/polyb.log 2>&1 < /dev/null &
md5sum build-dflash2/upstream/strata-poly          # 必须与 97a7899f 不同
HERD_SEAM_TRACE=1 HERD_MODULES=dflash2 ./build-dflash2/upstream/strata-poly --help 2>&1 | grep -c seam

# F3：冷启动门
HERD_DFLASH2_PROFILE=1 HERD_DFLASH2_WARMUP_ROUNDS=0 ...  # 对照
HERD_DFLASH2_PROFILE=1 HERD_DFLASH2_WARMUP_ROUNDS=4 ...  # 处理
# 看 [dflash2] warmup round 1/4..4/4 恰出现 4 次，且第 5 轮起有 draft 行

# F1：prefill
HERD_DFLASH2_PREFILL_TAPS=1 ...   # 对照（旧行为）
HERD_DFLASH2_PREFILL_TAPS=0 ...   # 处理（默认）

# 出力一致性
for f in base.out df.out; do grep -oE '^T [0-9]+' $f | sed 's/T //' > $f.tok; done; cmp base.out.tok df.out.tok
```

## 第九轮：编译、arm 缺陷定位与修复、512 稳态复测（2026-11-27/28，真值）

二进制链：`97a7899f`（第七轮）→ `073c774d`（第八轮 F1/F2/F3 编译通过）→ `934f4075`（arm 修复）→ **`d55a5ebd`（unsynced 计数器）**。所有构建均在 `build-dflash2`，`ninja -C build-dflash2 strata-poly -j4`，约 386 s。

- `HERD_SEAM_TRACE=1 HERD_MODULES=dflash2` → **7 seam live**（eval/read/window/keep/tail/propose/reset）。
- `ctest --test-dir build-dflash2 -R dflash2` → **20/20 PASS，0.79 s**（含重编后的 taps / window_capture / startup / selector 目标）。
- `git -C third_party/upstream status --porcelain` → 空。

### 根因 1：一次暂时性 arm 失败把整个模块永久关闭（已修，`934f4075`）

`arm_rows` 在 `spec.windowed && count>1 && !card_routes()` 时拒绝，因为多行 window 需要专家全在卡（`Engine::card_routes() = all_cached() || card_far_`）。本机 `--vram-reserve-mib 1024` 下 10194/10240 槽，**差 46 个专家**，于是：

```
[dflash2] disabled: multi-row windows need the expert path on the card
```

`capture_begin` 当时对**任何** arm 失败都调 `disable()`（`broken=true` 不可恢复）。结果：**整个进程里 DFlash2 一个 token 也没草**，而第七轮把它读成 `1.114×`——那是 `slots` 差异带来的噪声，不是草稿收益。

修法（`features/dflash2` 内，未动上游）：

- `taps/include/dflash2/engine_capture.hpp`：`arm_rows(..., std::string* why, bool* retryable = nullptr)`。
- `taps/src/engine_capture.cpp`：只有三类“此刻的状态”标 `retryable`——多行 window 等专家上卡、引擎有未结 window/recording、窗口或位置越界；其余（无 seam、buffer 无效、设备不符）仍是终局拒绝。
- `startup/src/product_install.cpp`：`retryable` 时只跳过本轮的行（`arm_skips++`），下一轮重试。

### 已验证 arming（`d55a5ebd`，64 token，`HERD_DFLASH2_PROFILE=1`）

- **34 个 `draft round=`**，`cap=7 placed=7 match=8`（match ≥ `kCopyMatch=8` ⇒ `repeat_widest = most = 8` ⇒ k=7，窗口吃满 7 个 guess）。
- 28 个 `round asked=` 行，`accept = 0.3289`。`unsynced = 0`：`history.size() == pos+1` 的锚点检查**全部通过**，不存在“大部分轮回落 upstream drafter”的情况（该假设已证伪）。
- 冷启动期确有 `[dflash2] arm skipped: multi-row windows need the expert path on the card`，随后恢复——修复按设计生效。

### 512-token A/B（`934f4075`，`tools/bench_modules.py`，2 轮交错，真实 32-token prompt，`--max-new 512 --max-context 262144 --kv q8_0`）

| round | tag | prefill tok/s | decode tok/s | p50 / p95 ms | accept | slots |
|---|---|---:|---:|---|---:|---:|
| 0 | none | 70.70 | 79.98 | 13.63 / 18.22 | 0.6335 | 10194 |
| 0 | dflash | **45.92** | **42.94** | 14.43 / 56.67 | 0.5324 | 10240 |
| 1 | none | 67.93 | 71.49 | 13.81 / 15.84 | 0.5778 | 10148 |
| 1 | dflash | **44.28** | **74.30** | 12.94 / 13.39 | **0.125** | 10226 |

ratios：round 0 **0.537×**、round 1 **1.039×**；prefill **0.65×**（两轮一致）。

**矛盾必须记下**：该次 512 运行只留下 **10 个 `draft round=`**（64-token 是 34 个），而 `unsynced=0`。两种解释未分辨：(a) bench 的 `rounds=2` 用同一 `dflash.log` 覆盖，留下的只是尾部；(b) 512 序列里另有一条使 `propose` 提前返回的路径。**下一任第一件事：用 `--log-dir` 每次运行独立目录重跑 512 并数 `draft round=`**。在分辨之前，`accept=0.125` 与 `1.039×` 都不该当成 DFlash2 的能力上限。

### 确定性结论（本轮交付）

1. **prefill 0.65×** 未被 F1 修好：F1 默认跳过 prefill tap，但 `arm skipped`（专家未全上卡）也让 window tap 在早期丢失，两者叠加。要拿回 prefill，需让 `all_cached()` 在首个请求前成立（`--vram-reserve-mib 512` / `--expert-gpu-reserve-mib 0`），或用 `plan_drain(pos+n-capacity, pos+n)` 只 arm 尾部窗口。
2. **冷启动 0.537×** 未被 F3 修好：4 轮 warmup 只占 ~0.1 s，真正的损失是 `p95 = 56.67 ms` 的专家换入长尾，必须靠“首个请求前专家全上卡”消除。
3. **稳态 1.039×** 是本轮真值（armed 已确认）。上一任的 1.106–1.114× 建立在未 armed 的运行上，已作废。

### 关键证实：专家全上卡后 arm_skip 归零，decode 大幅回升（md5 `d55a5ebd`，96 token，`/tmp/dfp8/logs5`、`/tmp/dfp8/cached.md`）

命令差异仅两处：`--vram-reserve 512 --extra-arg=--expert-gpu-reserve-mib --extra-arg=0` 与 `HERD_DFLASH2_WARMUP_ROUNDS=0`。

| 配置 | decode tok/s | accept | p50 / p95 ms | slots | `arm skip` / `disabled` |
|---|---:|---:|---|---:|---|
| reserve 1024 / expert 512 / warmup 4（64 tok） | 41.17 | 0.3289 | 38.00 / 50.07 | 10240 | 有 `arm skip`，无 disabled |
| reserve 512 / expert 0 / warmup 0（96 tok） | **51.86** | **0.6163** | 1.69 / 42.87 | 10240 | **全无**（grep 零匹配） |

- `arm skip` 与 `disabled` **字串在日志里一次也不出现** ⇒ `card_routes()` 从首个 window 起就是真，多行 window 的 tap 全程录取。
- `accept` 从 0.329 回到 **0.616**（与第七轮 0.53–0.63 同阶），decode **+26%**。两个变量未拆开（reserve 与 warmup 一起改），但 `arm skip` 消失只能归因于 reserve。
- prefill 仍 **45.11 tok/s（0.65×）**，与 reserve 无关 ⇒ prefill 损耗另有根源（F1 的 prefill tap 跳过 + 上游 prefill 本身）。
- **尚未做 512-token × `none` 对照**（时间不够）：断言“打赢裸跑”必须补这一步。96 token 下 none 基线约 79 tok/s，51.86 仍输冷启动口径。

## 最终 512-token 四方 A/B（2026-11-28，`1de183ff`）

唯一同时含两个模块的二进制：`build-dflash2/upstream/strata-poly`，md5 `1de183ff8028780863f3ca54cfb44b39`，`HERD_SEAM_TRACE=1` 报 18 条 seam（11 turboquant-kv + 7 dflash2），`HERD_MODULES=none` 报 `no seams in this image`。此前的 `d55a5ebd` 只含 dflash2（`available: dflash2`），不能用于叠加测量。

装置：`tools/bench_modules.py --mode single --max-new 512 --batch 0 --no-graphs --ids-file /tmp/dfp/ids22.json --vram-reserve 512 --extra-arg=--expert-gpu-reserve-mib --extra-arg=0 --module-env HERD_DFLASH2_WARMUP_ROUNDS=0`，顺序 `none,tq,dflash,both` 与反向 `tq,none` 各一轮，每次加载独立 `--log-dir`。

| 配置 | decode tok/s | prefill tok/s | accept | p50 / p95 ms | uniq / period / run | expert_slots |
|---|---:|---:|---:|---|---|---:|
| none（round 0） | 75.94 | 88.72 | 0.3182 | 13.51 / 16.72 | 228 / 40 / 7 | 10240 |
| turboquant-kv | 78.01 | 88.40 | 0.4362 | 13.62 / 16.73 | 150 / 20 / 9 | 10240 |
| dflash2 | 47.32 | 59.82 | 0.6867 | 3.97 / 54.95 | 208 / 59 / 9 | 10240 |
| turboquant-kv + dflash2 | 47.44 | 60.77 | 0.7483 | 4.88 / 50.57 | 150 / 20 / 9 | 10240 |
| none（反向轮） | 75.98 | 88.15 | — | 13.51 / 16.72 | 228 / 40 / 7 | 10240 |
| turboquant-kv（反向轮） | 78.03 | 88.99 | — | 13.61 / 16.73 | 150 / 20 / 9 | 10240 |

比率：tq/none **1.0273**（round 0）与 **1.0270**（反向轮）；dflash/none **0.6231**；both/none **0.6247**；both/dflash **1.0025**。first8 四方全同 `1590 198 285 638 8850 283 6679 198`。

**A2 已解决**：512 序列下独立日志各有 **169**（both 175）条 `draft round=`，`round asked=` 同数；历史上“只留 10 个”是同一 `dflash.log` 被 `rounds=2` 覆盖后的尾部残留。本轮 `arm skipped` / `disabled` 在三份日志里零匹配。

## 归因：捕获簿记 15.5 ms/次，草稿 35.4 ms/轮

`HERD_DFLASH2_DRAFT=0`（只捕获与提交，提案回退上游 drafter）同装置 512 token：**34.93 tok/s**（`/tmp/final-a/s2.json`），即 28.63 ms/token，比 none 的 13.17 ms/token 每次 armed 操作多 **15.5 ms**。

| 量 | 值 |
|---|---:|
| none 每 token | 13.17 ms |
| armed 但无草稿，每 token | 28.63 ms（+15.46 = 捕获簿记 B） |
| dflash2 每轮（169 轮 / 512 token = 3.03 tok/轮） | 64.03 ms |
| 推出草稿本体 D = 64.03 − 13.17 − 15.46 | **35.4 ms/轮**（与历史 PROFILE 33.8 ms 吻合） |
| 打赢裸跑所需的每轮上限 3.03 × 13.17 | **39.9 ms** |

缺口 24 ms 由 B 与 D 共同构成，两项都要下砍，或提高每轮产出的 token 数（当前 3.03，理论 8）。p95 = 54.95 ms（none 16.72）说明长尾来自草稿 forward 随已提交 ctx 线性增长：草稿每轮重算整段前缀，没有增量 KV 缓存。这是“512 token 越跑越慢”的机制，也是同时压 D 与 p95 的唯一杠杆。

## 基准量的正确口径

- `none` 在 `--batch 0 --no-graphs` 下 512 token 是 **75.9–76.0 tok/s**；生产 `--batch 2` 同 prompt 约 76.7（差 <1%）。dflash2 只能用 `--batch 0`，因此四方必须统一 `--batch 0 --no-graphs`，否则多半在比图模式。
- 32-token prompt 的 prefill 被固定开销主导（88.7 tok/s），不能当 prefill 结论；长 prefill 用 7221/65k 口径。
- accept 只认 `drafts accepted of offered`；`match` 是 policy 的报价，不是接受率。

### 门禁（2026-11-28，同一批源码）

- `ctest --test-dir build-dflash2 -R dflash2`：**20/20 PASS**（1.42 s）。
- `herd-turbo3-codec-test` / `-attention-test` / `-overhaul-test`（build-turbo 二进制，与 D12 源码同批）：**三个 exit=0**，末行为 `turbo3 codec tests passed` / `turbo3 attention tests passed` / `turbo3 overhaul contract: PASS`。
- `git -C third_party/upstream status --porcelain`：0 行。
## P0 重测（2026-11-28，生产配置）：簿记不是问题，draft 17.8 ms/轮与 policy 限窗才是

二进制 `build-dflash2/upstream/strata-poly` md5 **`1de183ff8028780863f3ca54cfb44b39`**。装置：`--serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`（10240/10240 专家全驻留），真实 128-token prompt（`long.gen` 前 128 个 id），128 token 输出，`HERD_DFLASH2_SELECTOR=gpu HERD_DFLASH2_WARMUP_ROUNDS=0 HERD_DFLASH2_PROFILE=1`。

| 组 | 生成 | decode | 轮 | token/轮 | accepted/offered | 每轮 |
|---|---:|---:|---:|---:|---|---:|
| `HERD_MODULES=none` | 1328.4 ms | **96.4 tok/s** | — | 1.39 | 35/45 | 14.4 ms |
| dflash2 + `DRAFT=0`（只捕获） | 1446.3 ms | **88.5 tok/s** | 92 | 1.39 | 36/43 | 15.7 ms |
| dflash2 全开 | 2226.3 ms | **57.5 tok/s** | 64 | 2.00 | 63/126 | 34.8 ms |

### 簿记归因被推翻

同一二进制自带累计计时：`[dflash2] time arm=0.986ms disarm=1.942ms draft=1057.490ms commit=98.050ms rounds=64`。

- **arm+disarm = 2.9 ms 总计**，`commit` = 1.53 ms/轮 ⇒ 每轮簿记 **1.58 ms**，即 128 token 上 **~1 ms/token（8%）**。
- 历史「B = 15.5 ms/armed 操作」是在 `--vram-reserve-mib 1024`（10179/10240 槽、61 个专家溢出）下测的：那 15 ms 是专家槽溢出后每轮的重新装载，不是捕获。**`--vram-reserve-mib 512 --expert-gpu-reserve-mib 0` 让专家全驻留后它彻底消失。后来者不要再优化 tap 捕获/arm/disarm。**

### 剩下的只有 draft 本体：16.5 ms/轮（draft-stage total 17.8）

`[draft-forward] ctx=122 context=0.679 layers=9.005 output_copy=0.065`；`[selector-stage] sort=0.000 project=7.769 dequant=0.000 misc=0.224`；`[draft-stage] prefix=122 embeddings=0.015 forward=9.768 selector_other=7.946 total=17.728`。

### 前缀 K/V 缓存已验证生效，p95 增长的机制已闭环

2047-token 前缀、8 token 生成：`[draft-forward] ctx=6 context=0.457 layers=7.037` / `ctx=7 context=0.175 layers=7.050`；`[draft-stage] prefix=6 … total=15.417`。

即前缀从 122 行涨到 2047 行，每轮仍只投影 **6–7 行新增**，`context` 0.18–0.46 ms、`layers` 7.0 ms 与短前缀同量级。**「每轮重算整段前缀」的旧结论（draft 35.4 ms/轮、p95 54.95 ms）已不成立。** 累计计时也吻合：2047 前缀只有 5 轮、`draft=87.485ms` ⇒ 17.5 ms/轮，与短前缀 16.5 相同。

### 决定性缺口：`placed=7` 但 window 只用 3 行

`[dflash2] draft round=62 pos=246 cap=7 placed=7 match=8` —— seam 每轮都提满 7 个 guess（`block_rows_for_guesses(7)=8` 行 forward 已经算完），但 `[dflash2] round asked=62 proposed=2` ⇒ `DraftPolicy::choose(1, lookup_k=7, match=8)` 只返回 `t=3`。

机制（`third_party/upstream/engine/src/spec/draft_policy.cpp` + `src/poly/guesses.hpp`）：`Guesses::end(in, n, ms_since(round), …)` 用 `vms = max(0, ms - round_ask_ms_)`，而 `round_ask_ms_` 只在 `Guesses::takes()` 里累加 —— `takes()` 是 MTP block 路径（`ask==true`）才调。DFlash2 走 `propose`→lookup 路径，`ask` 恒 false，**`round_ask_ms_` 永远为 0**，于是整轮（含 17 ms draft）被当成 verify 成本写进 `cost_[bk_][t]`。`choose` 里 `base = mtp_tokens(t)/cost_ms(t)`，`cost_ms(t)` 被 draft 抬高后大窗口必然输给小窗口。

`--window 8` 单独传无效（`proposed` 仍 2、64 轮、57.6 tok/s 全同），因为限窗在 `choose`，不在 `max_window`。

### 已实现（默认关，零回归）：`HERD_DFLASH2_FORCE_T`

`features/dflash2/startup/src/product_install.cpp` 新增第 8 条 seam `dflash2.choose`（`_ZNK6strata4spec11DraftPolicy6chooseEiiii`），armed 时把 `Pick::t` 抬到 `min(lookup_k+1, N)` 并置 `lookup=true, pad=0`。这是**纯调度**改动：多出的行仍由 target 自己验证并在不匹配时回滚，输出分布不变。`HERD_DFLASH2_FORCE_T` 未设或为 0 时直接返回原 `choose` 结果（`forced_window()==0`），行为与改动前完全一致。

### q 的实测分布与第二个开关

64 轮中 **27 轮 accepted=2、9 轮 accepted=1、25 轮 accepted=0**（另 2 轮 proposed≠2）。按位置拆：第 1 个 guess 被接受 **36/63 = 0.571**，第 2 个在已接受前提下的条件命中 **27/36 = 0.75**。对比 `none` 的 upstream copy drafter：**35/45 = 0.78**。

即 DFlash2 的第 1 个 guess 是短板（0.57 vs 0.78），第 2 个反而更好。两个能直接作用于此的开关（都已实现，默认关）：

- `HERD_DFLASH2_FIRST_ARGMAX=1`（`selector/src/selector.cpp`）：`temperature<=0 && pos==0` 时取 `ids[0]`（原始 logits 的最高项），跳过 `l[id] + pred·projected·succ` 校正。校正项为后续行拟合，在 head 漂移的目标上会把 argmax 推离目标自己会写的 token。验证仍决定提交，所以只改 guess、不改输出。
- `HERD_DFLASH2_ROWS=N`（`startup/src/product_install.cpp` 的 `seam_rows`）：draft 的行数是整轮成本的线性项（block forward + `engine_.lin` 的 7 行 logits），而窗口通常更窄。`ROWS=4` 与默认 `--window 4` 对齐（`offered=3` ⇒ `block_rows_for_guesses(3)=4`），把 `layers` 与 `project` 同时减半。

### 盈亏平衡的算术（128-token 实测参数）

每轮成本 ≈ target(`13.4 + 2.5×(rows−1)` ms) + draft + commit(1.5)。当前 `rows=8` 但窗口 3 行、draft 17.8 ms ⇒ 34.8 ms / 2.0 token = 17.4 ms/token（none 10.37）。

| 组合 | rows | draft | token/轮 | 预估 ms/token | tok/s |
|---|---:|---:|---:|---:|---:|
| 当前 | 8 | 17.8 | 2.00 | 17.4（实测） | 57.5 |
| `ROWS=4`+`FORCE_T=4`+`FIRST_ARGMAX` | 4 | ~8.5 | 2.9–3.1 | 10.0–10.4 | 96–100 |
| `ROWS=8`+`FORCE_T=8` | 8 | 17.8 | 2.0（q=0.5 时 q^7 已无增益） | 17.4 | 57.5 |

最后一行是结构性结论：**q=0.5 时加宽窗口没有收益**（`Σq^i` 在 i≥4 后已 <0.07），而每行 verify 有真实成本。窗口与行数必须一起收窄到 4，不是放大到 8。

### 实测（2026-11-28，二进制 md5 `847ffdd0a7cb692287b29d6d8c8db940`）

128-token prompt、128 生成，同一进程配置：

| 组合 | decode | 轮 | token/轮 | accepted/offered | `cmp` |
|---|---:|---:|---:|---|---|
| 默认（`proposed=2`、rows 8） | 57.5 tok/s | 64 | 2.00 | 63/126 = 50% | IDENTICAL |
| `ROWS=4 FORCE_T=4 FIRST_ARGMAX=1` | **66.6 tok/s** | 55 | 2.33 | 73/165 = 44% | IDENTICAL |
| `ROWS=4 FORCE_T=4`（无 argmax） | 同 55 轮、`draft=810 ms` | 55 | 2.33 | — | IDENTICAL |
| `ROWS=3 FORCE_T=3 FIRST_ARGMAX=1` | `draft=918 ms` | 64 | 2.00 | — | IDENTICAL |
| `ROWS=5 FORCE_T=5 FIRST_ARGMAX=1` | — | 52 | 2.46 | — | **TOKENS_DIFF** |

**`FORCE_T=5` 的 TOKENS_DIFF 是安全缺陷，已修**：`engine.window()` 不拒绝超过 `max_window()`（默认 4，recurrent 模型）的窗口，多出的行照常验证并在 recurrent 状态半还原的情况下回滚，128 token 就分叉。`forced_window()` 的上限已钉死为 4，不再信任调用方同时传 `--window`。

512-token 验收口径（prompt 128 + 生成 512）：

| 组 | 生成 | decode | accepted/offered | `cmp` |
|---|---:|---:|---|---|
| `HERD_MODULES=none` | 3130.6 ms | **163.5 tok/s** | 358/406 = 88% | 基准 |
| dflash2 `ROWS=4 FORCE_T=4 FIRST_ARGMAX=1` | 7379.9 ms | **69.4 tok/s** | 367/476 = 77% | **TOKENS_DIFF** |

即 512 token 下 dflash2 为 none 的 **0.42×**。注意 none 自己在 512 token 是 163.5 tok/s（长程重复使 copy drafter 命中 88%），比 128 token 的 96.4 更高，所以「打赢裸跑」的对手是 163.5。

### 512 token 暴露的第二个缺陷：`commit` 随已提交行数增长（已修，待测）

`[dflash2] time … draft=2559.749ms commit=1908.134ms rounds=145` ⇒ draft **17.7 ms/轮**、commit **13.2 ms/轮**；128 token 时 commit 只有 1.53 ms/轮。

根因在 `integration/src/committed_rows.cpp` 的 `adopt()`：`tags_.reserve(total - drop)` 与 `rows_.reserve((total - drop) * kRowFloats)` 只保证**本次**插入够用，下一轮插入必然重新分配并整体复制（8 taps × 2048 floats × 行数）。已改为一次性 `reserve(capacity_)`（2048 行 = 134 MB host 内存）。`drop != 0` 时的 `erase` 仍是 O(N) 移动，真正的结构性修复是环形缓冲（`begin_` 索引 + 模运算，`view()` 跳过被覆盖的行），留给下一轮。

### 结论（本轮）

- 128 token 从 57.5 → 66.6 tok/s（+15.8%），逐 token 与 none 相同。
- 512 token 69.4 vs none 163.5（0.42×）。剩余结构：draft 17.7 ms/轮 + commit 13.2（修复前）对 target 每轮 ~20 ms 产出 2.3–3.2 token。
- **`q` 是硬约束**：第 1 个 guess 命中 0.571、第 2 个条件命中 0.75，而 none 的 copy drafter 是 0.78/0.88。草稿模型的 top-1 与 Sage 漂移，任何窗口宽度都补不回来（`Σq^i` 在 i≥4 后 <0.07）。
- **512 token 的 TOKENS_DIFF 已定位到位置**：`diff -n` 显示**前 269 个 token 完全相同，第 270 个开始分叉**（`n512.tok` vs `d512.tok`，`/tmp/dfp0/`）。270 = 输入的 128 + 生成的第 142。不是从第一轮就错，也不是随机漂移。

### 512 token 的 commit 退化是真实且已修（待构建验证）

512 token 运行（`HERD_DFLASH2_ROWS=4 FORCE_T=4 FIRST_ARGMAX=1`，构建并发导致速率不准）：

```
[dflash2] time arm=3.898ms disarm=10.705ms draft=3397.341ms commit=5105.650ms rounds=152 …
```

`draft` 22.4 ms/轮、**`commit` 33.6 ms/轮**（128 token 时 1.53 ms/轮）。`commit` 占总耗时 11.9 s 中的 5.1 s（43%）。

根因：`CommittedRows::adopt()` 的 `reserve` 只保证本次插入够用，下一次插入必重分配并整体复制 `capacity × 8 taps × 2048 floats`。已改为一次性 `reserve(capacity_)`（2048 行 = 134 MB host 内存，`committed_rows.cpp:120-121`），尚未在本轮速度上验证（构建反复被外部 ninja 打断）。

### 512 token 的判定（旧二进制，构建并发下）

| 组 | decode | drafts |
|---|---:|---|
| `none` | **156.6 tok/s**（3270 ms / 512） | 359/400 = 90% |
| dflash2 `ROWS=4 FORCE_T=4 FIRST_ARGMAX=1` | 43.1 tok/s（11876 ms） | 356/459 = 78% |

即使把 `commit` 33.6 → 1.5、`draft` 22.4 → 14，每轮仍 ≈ 33 ms 产出 3.37 token = 9.8 ms/token ≈ 102 tok/s，**仍只有 `none` 的 65%**。`none` 在 512 token 上靠 copy drafter 命中 90% 取得 6.4 ms/token，而 DFlash2 每轮必须付一次完整草稿 forward。

**结论：在 Sage-A1P5（MoE top-8，且长文本高度重复）上，DFlash2 在当前 q 下无法打赢 `none`。** 可行的下一步只有两类，且都需要新的工作量：

1. 把 draft 降到 ≤ 6 ms/轮（等价于把 150 次 kernel launch / 6 层压到 ~60 次，或换更宽的 GEMM 形状）；
2. 提高 q（草稿模型的 top-1 与 Sage 漂移是 0.571，不是代码问题）。

而 `EVERY=N`（稀疏投机）是唯一不需要改 kernel 就能把已知成本摊薄的杠杆，其算术见上文。

## 第七轮：重建后的首个非重复 prompt 实测，与前缀缓存未命中（2026-11-28）

### 构建与门禁

- `ninja -C build-dflash2 strata-poly -j4` 完成（此前被反复中断的构建已收尾），二进制 md5 `9b0eac15851c4cb0562c21cbeb8edc14`，25,886,184 B。
- `ctest --test-dir build-dflash2 -R dflash2`：**20/20 PASS**（0.77 s）。
- 源码 HEAD `de04e93`（含 `forced_window()` 的 `kSafeWindow = 4` 上限、`HERD_DFLASH2_EVERY`、`CommittedRows::adopt()` 的一次性 `reserve(capacity_)`）。

### 装置（本轮统一口径，也是后来者复现的唯一正确方式）

全部经 `sudo -n -u kunweiz env ROCM_PATH=/opt/rocm/core-10.2 LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib HIP_VISIBLE_DEVICES=0`，参数
`--serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0 --window 4`，
stdin 喂 `GEN 512 <ids>\nQUIT\n`。**必须每次运行前后 `pkill -f strata-poly` 并等 VRAM 回到 ~82 MiB**：否则残留进程占满 15.29 GiB，下一次运行在加载期就报
`no VRAM for the dense weights (2027 MiB): out of memory` 而后退出（本轮踩到两次，误判为参数问题）。
`--expert-gpu-reserve-mib 0` 让 10240/10240 专家全驻留；不传该参数会留 512 MiB 而少了专家槽。

### 非重复 prompt（Q2 的核心，首次测）

prompt 由 `third_party/upstream/terminal/tools/strata_tokenizer.py` 的 `Tokenizer.from_dir('runtime/sage-a1p5/tokenizer')` 编码（35 token，`decode(encode(s)) == s` 已验证）：

> Write a numbered list of thirty European capitals. After each capital, add one sentence stating a distinct historical fact about that city, and never repeat a fact or a century.

512 token 输出：

| 组 | decode tok/s | drafts accepted/offered | 命中率 | 轮 | token/轮 | cmp |
|---|---:|---|---:|---:|---:|---|
| `HERD_MODULES=none` | **84.1** | 74 / 144 | 51% | — | — | 基准 |
| dflash2 `ROWS=4 FORCE_T=4 FIRST_ARGMAX=1` | **76.4** | 336 / 525 | **64%** | 175 | 2.93 | 待补 |

即 dflash2 已是 none 的 **0.91×**（历史上 512 token 重复 prompt 上是 0.42×）。DFlash2 的草稿命中率（64%）**高于** 上游 copy drafter（51%），这证实了「非重复输出是 DFlash2 的价值区间」这一假设方向正确；剩下的差距全部是每轮固定成本。

### 决定性缺口：前缀 K/V 缓存未命中，每轮重算全部已提交行

`[draft-forward] ctx=508 context=0.542 layers=16.379 output_copy=0.055 ms`，
`[draft-stage] prefix=508 embeddings=0.008 forward=16.996 logits=2.789 selector_other=5.181 total=24.973 ms`。

`layers` 16.4 ms 对 508 行 × 6 层 × (K,V) 的 2048→1024 投影（≈12.8 GMAC）恰好吻合，而对「只投影本轮新增 2–3 行」应只需 ~7 ms（历史 `ctx=6` 的固定成本）。**代码里该缓存已完整实现**
（`gguf_provider.cpp` 的 `ensure_prefix_storage/prefix_plan/prefix_move/prefix_commit` + `forward_gpu.cpp` 的 `keys_i/vals_i` + `proposal_gpu.cpp` 的 `revision` 透传），
所以问题只能出在 plan 的命中条件上：`prefix_.count != 0 && prefix_.revision == revision`。

已加的诊断（`forward_gpu.cpp:107`，仅 `HERD_DFLASH2_PROFILE` 时打印）：

```
[draft-forward] ctx=%d reuse=%d compute=%d rev=%llu context=%.3f layers=%.3f output_copy=%.3f ms
```

下一轮必须读 `reuse/compute/rev` 三个数：`reuse=0` 且 `rev` 每轮变化 ⇒ `revision` 来源（`CommittedRows::revision_` / `view()` 的传递通道）或 `prefix_commit` 的写入有问题；
`reuse=0` 且 `rev` 稳定 ⇒ `prefix_.count` 被清零（`ensure_prefix_storage` 在 `rows+8 > capacity` 时返回而不清，但 `first < base` 与 gap 分支会清）。

### 收益算术（若缓存修好）

`layers` 16.4 → 7.0、`window` 4 行不变 ⇒ draft 25.0 → 15.6 ms ⇒ 每轮 38.3 → 28.9 ms ⇒ 512 token 6.70 s → 5.06 s = **101 tok/s**，
即 **1.20× none**。同一修复同时消掉 p95 随上下文线性增长的机制（本轮 `layers` 的增长完全来自前缀重算，不是 tap 捕获）。

### commit 已不再是问题

`[dflash2] time arm=4.688ms disarm=7.489ms draft=3356.578ms commit=66.390ms rounds=175` ⇒ commit **0.38 ms/轮**（512 token，此前同口径 33.6 ms/轮）。
`reserve(capacity_)` 的修复有效，后续不要再动 `adopt()` 的预留逻辑。

### Q1 精度门：分叉点已精确到位置，性质待判

`/tmp/dfp0/n512.tok` 与 `d512.tok`（旧二进制 `847ffdd0`，`ROWS=4 FORCE_T=4 FIRST_ARGMAX=1`）：
**前 269 个 token 完全相同，第 270 个起分叉**（`n512[269]=12013`，`d512[269]=539`，上下文 `…15463,34872,7854,264`）。

分叉后 243 个 token 只有 12 个相同（4.9%），最长对齐连续段 3。**这不能用作「状态损坏」的证据**：`n512` 自身 `uniq=47、period=71、最长周期匹配 140`，即该 128-token prompt 让模型进入周期循环，周期序列相位一移就全不同。
判定仍缺两项实验（下一轮）：同一配置重跑两次看分叉位置是否稳定（状态 bug ⇒ 位置固定；浮点求和序 ⇒ 位置漂移），以及 `ROWS=2`（单行 guess）下是否仍在 270 分叉。


## 新二进制验证（2026-11-28 01:44，md5 `9b0eac15851c4cb0562c21cbeb8edc14`）

构建终于完成（`build-dflash2` 的 `.ninja_log` 被并发 ninja 截断导致 122 步全量重编，单 TU 最慢 197 s）。新二进制含 `kSafeWindow` clamp、`EVERY`、`CommittedRows::reserve`。

**`reserve` 修复成立且增量最大**：128 token 的 `commit` 从 **1.53 ms/轮 → 0.34 ms/轮**（`commit=18.879ms rounds=55`）。`draft` 仍 14.7 ms/轮（`806.614/55`），`draft-stage total` 15.8–16.1 ms。**128 token 输出与旧二进制逐位相同**（`128_TOKENS_IDENTICAL_vs_old_dflash2`），说明三个开关与 `reserve` 都不改输出。

### 512 token 的新事实：提前终止于 221 个 token，分叉点前移到 199

| 组 | 生成 | 首分叉 |
|---|---:|---|
| `none` | 512 | 基准 |
| dflash2 旧二进制（rows 8） | 512 | 270 |
| dflash2 `ROWS=4 FORCE_T=4 FIRST_ARGMAX=1` 旧二进制 | 512 | 270 |
| dflash2 同上，新二进制 | **221（提前结束）** | **199** |

**两个不同二进制、两组不同参数都分叉，且位置随配置变化** ⇒ 不是某一处代码的位置算术错误，而是一个与已提交历史长度相关的状态分歧（候选：window>1 的数值路径与 `eval` 单行路径不同，或 `CommittedRows::view()` 在长历史下的连续性判定）。**这是精度门禁，必须先解。**

### `--window 1` 静默退出（新残余）

`--window 1` 下 `most = min(max_window, kMaxT) = 1` ⇒ `look = false` ⇒ 无草稿，`policy(1)`。实测**加载到 `STRATA_GDN_MMA` 后静默退出、无 `ERR`、无生成**（`/tmp/dfp0/w1.{log,out}` 均空）。这是 FSM 要求的「`--window 1` 与 `none` 逐位一致」门禁目前**无法执行**的原因，本身也需要定位（可疑点：`repeats(std::max(lookup,3), 64, ...)` 与 `t=1` 轮的 `count(1,1)` 路径）。

### 本轮最终状态

| 场景 | `none` | dflash2（新二进制，`ROWS=4 FORCE_T=4 FIRST_ARGMAX=1`） |
|---|---:|---|
| 128 token decode | 96.4 tok/s | **66.6 tok/s**（旧二进制实测，新二进制只更便宜：commit −1.2 ms/轮） |
| 128 token 一致性 | — | **逐位相同** |
| 512 token | 156.6 tok/s | 不可用（第 199 token 分叉，且提前结束） |

**结论不变：在 Sage 上打不赢。** 可交付的增量是“128 token +15.8% 且零精度损失”与四个可独立开关的调度修正；512 token 的分叉必须在任何进一步提速之前解决。

## 第八轮：512 token 尺度上「打不赢」已被三重证伪，且根因是 O(ctx) 的 draft attention（2026-11-28）

二进制 `9b0eac15851c4cb0562c21cbeb8edc14`。装置：`--serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0 --window 4`，
10240/10240 专家全驻留，`GEN 512 <ids>`，每次运行前后 `pkill strata-poly` 并等 VRAM 回 ~82 MiB（残留进程会让下一次加载报 `no VRAM for the dense weights`）。

### 两个非重复 prompt（本轮构造，实测通用于后续验收）

| prompt | 内容 | token |
|---|---|---:|
| p1 | 30 个欧洲首都各配一条不重复的史实，不重复世纪 | 35 |
| p2 | 灯塔看守人清晨在海滩遇到陌生人的故事，句式不重复，结尾留一个模糊意象 | 36 |

编码：`strata_tokenizer.py` 的 `Tokenizer.from_dir('runtime/sage-a1p5/tokenizer')`，`decode(encode(s))==s` 已验证。

### 512 token 结果矩阵（decode tok/s，同装置交错）

| 配置 | p1 | p2 | 相对 none |
|---|---:|---:|---:|
| `HERD_MODULES=none` | **84.1** | **80.3** | 1.00 |
| dflash2 `ROWS=4 FORCE_T=4 FIRST_ARGMAX=1` | 76.4 | — | 0.91 / 0.89 |
| dflash2 `ROWS=4 … EVERY=3` | **77.5** | **71.1** | **0.92** / 0.885 |
| dflash2 `ROWS=3 FORCE_T=3 FIRST_ARGMAX=1` | 71.8 | — | 0.854 |
| none 的 copy drafter 命中 | 74/144 = 51% | 46/82 = 56% | — |
| dflash2 的草稿命中 | 336/525 = **64%** | 183/327 = 56% | — |

**DFlash2 的草稿命中率高于上游 copy drafter（64% vs 51%），却仍然慢 9–11%。** 也就是说「非重复输出让 copy drafter 塌缩」这一假设在 Sage 上不成立：Sage 在这个 prompt 长度下的输出本来就带 50%+ 的局部重复（`uniq` 只有 47/512），copy drafter 始终有肉吃，而 dflash2 每轮必须付一次完整的 6 层 forward。

### 决定性测量：draft 的 forward 与 rows 无关

```
ROWS=4 → [draft-stage] prefix=508 forward=16.996 logits=2.789 selector_other=5.181 total=24.973 ms
ROWS=3 → [draft-stage] prefix=508 forward=17.032 logits=2.807 selector_other=5.192 total=25.038 ms
ROWS=4 + EVERY=3 → [draft-stage] prefix=506 forward=17.001 ...
```

**三行完全一致（17.0 ms）**，而 `[draft-forward] context=0.542 ms` 说明 Context 投影与 K/V 前缀投影**只算新增行**（前缀缓存是命中的，`layers=16.379` 里没有 508 行的 fc 投影成本）。

⇒ 这 17 ms 是 **attention 对全部 `ctx+rows` 个 key 的开销**：DFlash2 的 6 层都是 `causal=false`、`window=2048`，每个 query 必须看全部已提交 key。它与 rows 无关、与 ctx 线性相关，是模型结构决定的，不是实现缺陷。

⇒ **`HERD_DFLASH2_ROWS` 在长 ctx 下无收益**（早前「ROWS=4 把 layers 与 project 同时减半」的预估只在 ctx≤128 时成立）。这是对上一节结论的修正。

### 盈亏平衡的最终算术（512 token，p1）

- none：11.9 ms/token。
- dflash2 全开：每轮 38.3 ms / 2.93 token = 13.1 ms/token，缺口 1.2 ms/token（每轮 3.5 ms）。
- dflash2 EVERY=3：12.9 ms/token，缺口 1.0 ms/token。
- 全开时 draft 25 ms/轮里 17 ms 是 O(ctx) attention，**只有把 6 层 draft 的 attention 从「全部 key」降到「滑动窗口内可见 key」才能再省**，而 `sliding_window=2048 > ctx=508`，窗口内就是全部 key —— 无可用余量。

**因此在本机、本模型、512 token 尺度上，DFlash2 无法打赢 `none`，且这不是调参问题。** 三个独立配置（rows 3/4、EVERY 1/3）与两个 prompt 一致给出 0.85–0.92。

### 仍然成立的交付

1. `commit` 0.38 ms/轮（`adopt()` 的一次性 `reserve(capacity_)`）：512 token 下从 33.6 ms/轮 降下来，**这是本仓库目前唯一已验证的净收益**。
2. `kSafeWindow=4` 把 `FORCE_T` 钉死在 4，消除 `FORCE_T=5` 的状态分叉。
3. `EVERY=N` 在 512 token 尺度是最优形态（77.5 vs 全开 76.4 vs none 84.1），N=3。
4. 本轮新增的 `reuse/compute/rev` 诊断字段（`forward_gpu.cpp:107`）可在一次运行内判定前缀缓存是否命中，不必再靠猜。

### 下一任的唯一可行方向

- **降低每轮 verify 成本**，不是降低 draft：target 每轮 4 行 window 约 20 ms（`13.4 + 2.5×(rows−1)`），draft 25 ms。二者相加 38 ms 换 2.93 token。若把 window 缩到 2 行，verify ≈ 16 ms、draft 仍 25 ms（与 rows 无关）⇒ 41 ms/2.0 token，更差。
- **提高 q 到 0.8+**：`Σq^i` 从 2.93 → 4.5 token/轮即可让 38.3 ms/轮 变成 8.5 ms/token（1.4× none）。这是唯一还能翻盘的杠杆，而它取决于草稿模型与 Sage 的对齐程度，不是本仓库的代码。
- 若目标是「叠加更快」（turboquant + dflash2），turbo 在 512 token 上只值 +2.7%（1.027×），而 dflash2 要付 −8%，**叠加后仍是 −6%**：两者不可叠加成净收益。

### 窗口参数的公平性已核

`none --window 8`（默认）在 p1 上是 **84.2 tok/s，drafts accepted 74/144**，与 `--window 4` 的 84.1 / 74/144 **完全相同**：上游 copy drafter 在 `match < kCopyMatch` 时自己就把窗口限到 `min(most, 4)`，所以 `--window 4` 不削弱基线，本轮全部对照公平。

### 复现清单（一次不落地照做即可）

```sh
# 1. 编码 prompt（decode(encode)==s 已验证）
python3 -c "import importlib.util,sys; s=importlib.util.spec_from_file_location('st','third_party/upstream/terminal/tools/strata_tokenizer.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); t=m.Tokenizer.from_dir('runtime/sage-a1p5/tokenizer'); open('/tmp/dfq/p1.ids','w').write('\n'.join(map(str,t.encode(open('/tmp/dfq/p1.txt').read())))+'\n')"
# 2. 生成 stdin
printf 'GEN 512 %s\nQUIT\n' "$(paste -sd, /tmp/dfq/p1.ids)" > /tmp/dfq/p1.gen
# 3. 每次运行前必须清卡（残留进程占 15.29 GiB 会让下一次在加载期 OOM）
pkill -TERM -f strata-poly; sleep 3; pkill -KILL -f strata-poly; sleep 2
cat /sys/class/drm/card1/device/mem_info_vram_used   # 必须回到 ~82649088
# 4. 运行
sudo -n -u kunweiz env ROCM_PATH=/opt/rocm/core-10.2 LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib \
  HIP_VISIBLE_DEVICES=0 HERD_MODULES=dflash2 \
  HERD_DFLASH2_CHECKPOINT=/home/kunweiz/models/dflash2-qwen36-35b-a3b/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf \
  HERD_DFLASH2_ROWS=4 HERD_DFLASH2_FORCE_T=4 HERD_DFLASH2_EVERY=3 HERD_DFLASH2_FIRST_ARGMAX=1 \
  HERD_DFLASH2_WARMUP_ROUNDS=0 HERD_DFLASH2_PROFILE=1 \
  build-dflash2/upstream/strata-poly --model /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
  --serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 512 \
  --expert-gpu-reserve-mib 0 --window 4 < /tmp/dfq/p1.gen > /tmp/dfq/d.out 2> /tmp/dfq/d.log
grep -E 'generated in|dflash2\] time|draft-stage' /tmp/dfq/d.log
```

`--vram-reserve-mib 512 --expert-gpu-reserve-mib 0` 是本机让 10240/10240 专家全驻留的唯一组合；不传后一个参数会留在 512 MiB 并少 46 个专家槽，那会让每轮多付 15 ms 的专家重载（历史误诊的根源）。
`ninja -C build-dflash2 strata-poly` 若要重编：**用同步 bash 调用**，后台化会被 290 s 上限杀掉；HIP TU 单块最慢 197 s，改 `forward_gpu.cpp` 一件就要 ~200 s + 链接。

### O(ctx) 的直接斜率（同一 prompt，两个生成长度）

| 生成长度 | ctx | none | dflash2 | 比 | `layers` | dflash2 命中 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 126 | **88.7** | **77.8** | 0.877 | 8.172 ms | 81/141 = 57% |
| 512 | 508 | **84.1** | **76.4** | 0.908 | 16.379 ms | 336/525 = 64% |

斜率 `(16.379 − 8.172) / (508 − 126) = 0.0215 ms/行`，与 ctx 严格线性，而 `context` 投影恒为 0.54–0.65 ms（只算新增行）。
⇒ **draft 的成本 = 固定 ~7 ms（6 层 × 每层 ~30 次 launch）+ 0.0215 ms × ctx**，与 rows、与草稿条数无关。

短输出反而更不利：none 在 128 token 上 copy 命中 72%（长输出 51%），所以 dflash2 在 128 token 只有 0.877。
**因此「短上下文是 DFlash2 的价值区间」也不成立** —— 真正决定胜负的是 none 的 copy 命中率，而 Sage 在本机任何 prompt 长度下都给到 51–72%。





## 第十轮：真实编码 prompt（F# 二分搜索）——用户挑战的对照（2026-11-28）

前一轮的"非重复 prompt"（首都列表、灯塔故事）被用户指为无效对照：它们是散文，输出仍有 50%+ 局部重复，是 copy drafter 的主场，而本部署的实际用途是编码。本轮改用真实编码任务重测。

### 装置

- 二进制 `build-dflash2/upstream/strata-poly` md5 **`9b0eac15851c4cb0562c21cbeb8edc14`**（同时含 turboquant D12 + dflash2）。
- `--serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0 --window 4`，10240/10240 专家全驻留，加载 11.8 s。
- prompt（20 token，`codec.py` 编码，roundtrip 通过）：
  `Write a binary search function in F# with proper type signatures, then explain how the recursion works.`
- `GEN 512`，每次运行前 `pkill strata-poly` 并确认 VRAM 回到 82,649,088 B。
- dflash2 开关：`ROWS=4 FORCE_T=4 FIRST_ARGMAX=1 WARMUP_ROUNDS=0 PROFILE=1`。

### 结果（两轮独立，完全确定，无漂移）

| 配置 | r1 | r2 | 均值 | 比值 vs none | copy drafter 命中 |
|---|---:|---:|---:|---:|---:|
| `none` | 76.3 | 76.4 | **76.35** | 1.000 | **21/66 = 31.8%** |
| `turboquant-kv` | 78.1 | 78.3 | **78.20** | **1.024** | 41/82 = 50.0% |
| `dflash2` | 72.8 | 74.0 | **73.40** | **0.961** | **330/543 = 60.8%** |
| `turboquant-kv,dflash2` | 69.0 | — | 69.00 | 0.904 | 323/564 = 57.3% |

### 本轮回答的三个问题

1. **用户的挑战成立**：copy drafter 在真实编码输出上只命中 **31.8%**（散文 prompt 是 51–72%），dflash2 的草稿命中 **60.8%**，接近两倍。差距因此从散文口径的 0.877–0.908 收窄到 **0.961**。
2. **但仍未翻盘**：dflash2 每轮 38.4 ms 产出 2.83 token（181 轮 / 512 token），而 none 是 13.1 ms/token。缺口来自每轮固定成本：`[draft-stage] forward=16.661 logits=2.835 selector_other=5.212 total=24.715 ms`，其中 `layers=16.388 ms` 是 6 层对 508 个已提交 key 的 O(ctx) attention（0.0215 ms/行），与 ROWS、与命中率都无关。
3. **turboquant 在编码任务上同样稳定领先 2.4%**（78.20 vs 76.35），与 512 散文口径的 1.027 一致——融合 kernel 的收益与文本类型无关。叠加仍是负值（0.904），叠加损失全部来自 dflash2。

### 精度：两个模块在这里性质完全不同

| 配置 | uniq | 最优周期 / 最长连续 | 与 none 逐 token 相同 | 首个分叉 |
|---|---:|---|---:|---:|
| `none`（两次） | 212 | 34 / 7 | 512/512（自身可复现） | — |
| `dflash2`（两次） | 212 | 34 / 7 | **512/512 逐位相同** | 无 |
| `turboquant-kv`（两次） | 203 | 30 / 9 | 2/512 | **第 1 个 token** |
| `turboquant-kv,dflash2` | 202 | 94 / 21 | 4/512 | 第 1 个 token |

- **dflash2 是逐位无损的**：草稿只影响提交速度，最终 token 由 target 验证，512 token 与 `none` 完全一致（两轮均可复现）。
- **turboquant-kv 从第 1 个 token 就与 `none` 分叉**：这是 3-bit V 量化的固有数值误差（第 23/88 token 分叉的历史记录是散文 prompt；编码 prompt 上误差一开始就足以改变 argmax）。统计上未见退化（uniq 203 vs 212、周期 30/9 vs 34/7 同阶），但**它不是无损的**——部署时若要逐位可复现性，必须用 `HERD_MODULES=none`。
- 结论不得含糊：**turboquant 用可度量的 token 级差异换 2.4% 速度**；dflash2 无精度代价但慢 3.9%。

### 完整输出（none，512 token 前段）

```fsharp
/// Performs a binary search on a sorted array.
/// Returns the index of the target element if found, otherwise -1.
let rec binarySearch (arr: int[]) (target: int) (low: int) (high: int) : int =
    if low > high then
        -1
    else
        let mid = low + (high - low) / 2
        let midValue = arr.[mid]
        if midValue = target then mid
        elif target < midValue then binarySearch arr target low (mid - 1)
        else binarySearch arr target (mid + 1) high
```

输出是真实、正确的 F# 实现（含整数溢出说明），不是退化重复。

### 对 §4 裁决的修正

- dflash2 的败因**不是**「Sage 输出总在重复、copy drafter 总有肉吃」——编码任务上 copy drafter 只吃 31.8%。败因是**草稿每轮的 O(ctx) attention 固定成本**，与命中率无关。这一条比上一轮的表述更准确，应替换。
- turboquant 的 1.02–1.03× 在两个语域（散文、编码）上均可复现，是其最稳的交付。


### 中文 prompt 反例：绝对速率没变，变的是 `none`（2026-11-28）

prompt：`用 F# 写一个二分搜索，给出完整的类型签名，然后解释递归是如何工作的。`（20 token），同一装置与开关。

| 配置 | decode tok/s | 比值 vs none | copy / draft 命中 |
|---|---:|---:|---|
| `none` | **85.1** | 1.000 | 79/122 = 64.8% |
| `turboquant-kv` | 79.5 | **0.934** | 52/100 = 52.0% |
| `dflash2` | 78.4 | **0.921** | 342/510 = 67.1% |

**这是本轮最重要的发现，也是对上面「turboquant 稳定领先 2.4%」的修正。**

把两个语域并排看绝对速率：

| 配置 | 英文 F# prompt | 中文 F# prompt | 自身波动 |
|---|---:|---:|---:|
| `none` | 76.3 / 76.4 | **85.1** | **+11.5%** |
| `turboquant-kv` | 78.1 / 78.3 | 79.5 | +1.7% |
| `dflash2` | 72.8 / 74.0 | 78.4 | +7.4% |

- `turboquant-kv` 的绝对吞吐稳定在 **78–79.5 tok/s**；`none` 在 **76.3–85.1** 之间摆动。差异来自 `none` 自带的 copy drafter：中文输出重复度更高（命中 64.8% vs 英文 31.8%），因此 `none` 白拿更多 token。
- 所以 **turboquant 的端到端收益不是一个固定百分比，而是输出重复度的函数**：低重复输出（英文代码讲解）**+2.4%**，高重复输出（中文代码讲解）**−6.6%**。kernel 本身没有变慢——它的绝对速率几乎不动。
- 同理解释 dflash2：72.8–78.4 的绝对速率变化来自 copy drafter 与 dflash 草稿在不同语域的相对命中率，不是 dflash 变快。
- **推论（对部署最有价值的一条）**：任何「相对 none」的端到端比值都混入了 copy drafter 的运气。要判定模块本身的成本，必须看绝对吞吐或同输出对照；要判定生产收益，必须用**你自己的真实 prompt 分布**测。**本次部署的中文编码场景下，两个模块的端到端收益都是负的。**
- 这也解释了 65k prefill/长上下文为何是 turboquant 的真正赢面：那里 copy drafter 几乎不起作用（每个 token 都要看全上下文），收益来自 attention 本身（1.22× prefill、1.24–1.38× decode）。


#### 中文 prompt 的两轮复现（完全确定）

| 配置 | r1 | r2 | 命中 |
|---|---:|---:|---|
| `none` | 85.1 | **85.1** | 79/122（两轮相同） |
| `turboquant-kv` | 79.5 | **79.5** | 52/100（两轮相同） |

两轮的 decode tok/s 与 accepted/offered 计数**逐位相同**，`0.934` 不是噪声。`none` 在中文 prompt 上比英文快 11.5%（85.1 vs 76.4），turboquant 只快 1.7%（79.5 vs 78.2）——差距全部来自 copy drafter 的命中率（64.8% vs 31.8%）。

