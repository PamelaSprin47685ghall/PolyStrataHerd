# TP3 BAR2 P2P Direct-VRAM Mutual Push Patch

## 基准版本
本补丁（514 行）直接从 `.71` 现役源码（相对于 `/home/kunweiz/tp3_p2p_bench/bak_tp3_p2p/`）重新生成：
- `musa_sym_tp3.hpp`（567 行 -> +14 行）
- `musa_sym_tp3.hip`（5273 行 -> +230+ 行）

> 注意：本地仓库 `features/grouped-moe/src/musa_sym_tp3.{hpp,hip}` 为旧快照（不含 `.71` 上已验证的 13 项 TP3 Prefill 开关），切勿直接将此补丁应用到本地旧快照。

## 改动内容（已同步 `.71` 两项关键 Bugfix）
1. **新增环境变量开关（默认 OFF，fail-closed）**
   - `HERD_ROCM_SYM_TP3_P2P`：未设/`""`/`"0"` -> `false`，`"1"` -> `true`，其余值打印 `FATAL` 并 `std::abort()`。
   - 新增查询接口：`sym_tp3_p2p_enabled_by_env()`、`sym_tp3_p2p_active()`。
2. **Receiver-Owned VRAM Mailbox（零跨 PCIe 读 + L2 一致性修复）**
   - 在各接收方 `dst` 本地 VRAM 使用 **`hipExtMallocWithFlags(..., hipDeviceMallocUncached)`** 分配 `p2p_prefill_buf_d` / `p2p_prefill_flag_d` / `p2p_prefill_ack_d`，避免 gfx1030 GL2 缓存读取到对端 BAR2 posted write 前的陈旧数据；失败自动回退至 Coherent-Host。
3. **双路 Posted Write Kernel 与双缓冲 ACK 修复**
   - `sym_tp3_push_bulk_fp16_p2p_kernel<FUSE_MOE>`：使用 `wait_seq = (seq > 2u) ? (seq - 2u) : 0u`（修复双缓冲 ACK 死锁，不再使用旧 `prev_epoch`）；向 `peer_a`/`peer_b` VRAM 投掷 FP16x8 数据与 release flag。
   - `sym_tp3_wait_reduce_bulk_fp16_p2p_kernel<NOFENCE>`：严格在本地 VRAM 等待 flag 并读取接收缓冲，按 `(v0+v1)+v2` 求和后向对端回写 `ack = seq`。
4. **当前边界与已知未完成项（重要区分）**
   - **“全投掷路线（All-P2P）”尚未完整覆盖**：`sym_tp3_allreduce_bulk_fp16_gr_norm` 与 `sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm` 仍带 `|| rt.p2p_active` 守卫而强制退回到非融合 `push` + `wait_reduce`。
   - **“真计算/通信交错 Tik-Tok”尚未实现**：当前 `p2p_active` 在 `sym_tp3_allreduce_inplace_fmt` 里只是同 stream 的 `push/push/wait/wait` 对半分半，不包含真正的微批/跨层计算交错（`push tik -> compute tok -> wait tik`）。
   - 静态契约测试 `features/grouped-moe/tests/rocm_wave_r21c_sym_tp3_runtime_test.py` 存在 `R2_FORBIDDEN_PEER_ACCESS` 规则，待 P2P 端到端收益与 0-ULP 验证通过后同步更新。
