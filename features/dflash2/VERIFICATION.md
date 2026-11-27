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
