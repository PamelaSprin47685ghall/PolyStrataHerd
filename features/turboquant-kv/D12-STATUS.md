# D12 当前状态（2026-11-27，最后一手 devops.turbo3）

**最终二进制 md5 `b7dcae63`（不是 `c0eb4e61`）。** MEASUREMENTS/VERIFICATION/SKILL 里写着
`c0eb4e61` 的地方都应当读成 `b7dcae63`：前者包含一个已回滚的批量门改动，后者没有。

## 已交付

- `src/attention_overhaul.hip` 新增 `ov_fused_turbo3` + `kFuseKeys = 256`，`ov_launch_split` 在
  `bound > 4096` 时走 fused + `ov_merge`。
- `tests/turbo3_overhaul_test.cpp`：`check_split_k` 加 `recorded`（device `at`），新增 4097 /
  4097-recorded / 6000 / 8193-recorded。`ctest -R turbo3` 3/3 PASS。
- `bound <= 4096` 的快路径与 `attend_seqs_turbo3` 的 4096-key 门**都保持原样**。

## 实测

| 场景 | none | tq | 比值 |
|---|---:|---:|---:|
| 65k decode（GEN 128，65536-token prompt） | 37.77 / 36.31 | **46.98** | **1.2438** |
| 65k prefill | 657.85 / 658.94 | 805.73 | 1.2248 |
| 512 单流（GEN 512） | 75.10 | 74.92 | 0.9976 |
| 512 真并发 BGEN | 82.42 combined | 未取得干净数据 | — |

65k 前 8 token 与 `none` 逐位一致；512 单流 p50 13.67 vs 13.68 ms。

## 已回滚：批量门放宽

把 `attend_seqs_turbo3` 的 `row.keys > 4096` 整批回落去掉（`c0eb4e61`）后，512 token 真并发
BGEN 出现 `error: engine closed stdout`、7.47 s 即停、每槽 190 token、combined 50.88 vs none 83.11。
日志 `badm-tq-1.log` 末尾只剩 `BT` 行，无 abort 文本。**原因未查明前不接这条门**，源码已恢复
`row.keys > 4096 → fast = false`，重建后 md5 回到 `b7dcae63`（与只加 fused 的产物逐位相同）。

## 未测（勿当结论）

1. 回滚后的 512 真并发未取得干净数据：两次尝试都被同机并发基准打断（`tq512g.py` 期间
   出现 slots 10019/10000 与 4.37 tok/s 的污染对，`tq512p.py` 期间 tq 轮直接
   `engine exited before READY`，none 轮正常 82.42）。需独占 GPU 重测。
2. 65k 双并发（批量路径）未测；批量仍走 `ov_split_seqs`。
3. 262136 满载未测。
4. fused 只在 `!q8_values && heads == kv_heads*8` 启用。
