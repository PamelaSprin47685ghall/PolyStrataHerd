# 回归：9b0eac15 快 46% 但第 5 个 token 就分叉（2026-11-28，devops.dflash3）

二进制 `build-dflash2/upstream/strata-poly` md5 **`9b0eac15851c4cb0562c21cbeb8edc14`**（HEAD `de04e93` + 并发的 `HERD_DFLASH2_EVERY`）。

## 实测

512-token（prompt 128，`/tmp/dfp0/p128g512.gen`），生产配置 `--serve --batch 0 --no-graphs --max-context 4096 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`，`HERD_DFLASH2_SELECTOR=gpu PROFILE=1 WARMUP_ROUNDS=0 ROWS=4 FORCE_T=4 FIRST_ARGMAX=1`：

| 二进制 | decode | accepted/offered | 与 none 首个分叉位置 | 不同位置数 |
|---|---:|---|---|---:|
| `847ffdd0`（旧） | 69.4 tok/s | 367/476 = 77% | token 270（整体错位 1） | 231 / 512 |
| `9b0eac15`（新） | **101.1 tok/s** | 366/438 = **83.6%** | **token 5**（真分叉，非错位） | 369 / 512 |

前 4 个 token 两者都是 `42753 466 78161 440`；第 5 个 none/旧 = `264`，新 = `799`。

即：`CommittedRows::adopt` 的 `reserve(capacity_)` 把 `commit` 从 ~13 ms/轮压掉了（**+45.7%**，这是真收益），但同时把输出改错了。

## 新二进制相对旧二进制只多了三样

1. `forced_window()` 上限钉到 `kSafeWindow = 4` —— 传 `FORCE_T=4` 时是 no-op。
2. `CommittedRows::adopt` 改为 `reserve(capacity_)`（2048 行 = 134 MB）。
3. `HERD_DFLASH2_EVERY`（默认 1），本次未启用。

只有 (2) 能改变数值，而 host 侧 `std::vector::reserve` 本身不该改变数值。

## 最可能的解释（按可能性）

`reserve(capacity_)` 让 `rows_` 的地址**稳定**了。改前每轮 realloc，因此任何跨轮缓存下来的 `PrefixContext::features`（`CommittedRows::view()` 返回的是指向 `rows_` 内部的裸指针）都在指向已释放内存 —— drafter 因此多数时候产出坏草稿，被 target 大量拒绝（77%）。改后指针稳定，一个**陈旧但可读**的前缀被喂给 block，于是草稿更“干净”（83.6%）却是基于错误的行算出来的。

这个假设正好解释观测到的组合：**更快且更错**。

次选：134 MB 预留改变了分配行为，使某处未初始化读落到不同字节。

## 一步确认

把 `reserve(capacity_)` 改回 `reserve(total - drop)`，只留 clamp，重建后跑同一条 512 命令：

- 若第 5 个 token 回到 `264` 且速度回落到 ~69 tok/s ⇒ 触发者是 reserve，根因是上面那个指针生命周期；
- 修复方向：`view()` 把可见行拷进每轮独立缓冲，或让 store 从构造起就是固定容量（永不 realloc）；
- 然后再测，目标同时拿到 101 tok/s 与 512 token 逐位一致。

**在那一步完成前不要采用 9b0eac15。**
