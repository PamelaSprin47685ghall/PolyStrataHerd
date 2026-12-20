# PolyStrataHerd — Agent Handoff & Operating Rules

本文件是 `/home/kunweiz/PolyStrataHerd` 的精简权威交接手册（2026-12-20 整理版，已合并原 `.agent/skills/` 与 `.agents/blog/` 的长期有效规范与避坑；逐日历史流水账与 ELF 审计全表保留在 git 历史 `43f0bce` 及之前提交中）。

---

## 1. 硬性红线（绝不可违背）

1. **一字不改上游**：`third_party/upstream` 为只读 git submodule（`PolyStrata`，pinned @ `d62dfacbe185dfbb447e79c5fb1091ae189afc64`）。交付前必验 `git -C third_party/upstream status --porcelain` 为空；严禁提交 `.agents/`；严禁引入无关外链 URL（落盘后须 `grep google.com` 复核防渲染污染）。
2. **四层无环架构、7 道 Chesterton 栅栏与模块接入流程**（`cmake/HerdFeatureModule.cmake`）：
   - **分层与职责**：**L0** 上游 + Dobby（pinned `5dfc8546...`）→ **L1** `modules/` → **L2** `features/<name>/`（`herd_declare_feature`）→ **L3** 可执行目标（`herd_attach_features`，严禁挂 `STATIC`/`OBJECT` 或建聚合 `INTERFACE`）。`features/core` 严禁包含上游头文件或产品库；`features/probes` 仅作诊断探针、绝不随产品发布。
   - **7 道栅栏**：仅靠 linker section 生效必须用 `OBJECT` 库；描述符节 `[1]` + `aligned(8)` + null anchor + `HERD_ATTR_RETAIN`；唯一 `constructor(102)` 安装器（无 `constructor(101)` 注册器）；无动态初始化 `std::atomic<bool>` 自旋锁；按 TU 属主目录施加 `-fno-inline -fpatchable-function-entry=16`；CMake 必填项用 `DEFINED` 判空；未解析符号/未知取值**必须 fail-closed**（`fprintf` + `std::abort()`），严禁静默 no-op。
   - **新增 Feature 标准 5 步**：(1) 在 `features/<name>/CMakeLists.txt` 用单次 `herd_declare_feature(...)` 统一声明 option/sources/hook TUs/tests；(2) 按相对上游引擎树路径声明 `HOOK_UPSTREAM_TUS`；(3) seam 目标须为 pinned archive 中的 out-of-line 符号且缺失必 fail-closed；(4) 开关关闭时与上游位一致、开启时通过数值门；(5) 按依赖顺序加入 `features/CMakeLists.txt`。
   - **构建选择**：支持 `-DHERD_FEATURES="none"`、`-DHERD_FEATURES="all,-<name>"`（`default` 解析为空集属合法配置），运行期可用 `HERD_SEAM_TRACE=1` 核验 live seams。
3. **测试机 Watchdog 准入、带伤硬复位与禁关机停狗红线**：
   - **带伤严禁软重启或卸载驱动**：只要机器出现 GPU 驱动异常、内核显存池泄漏、`mtgpu` oops/引用计数异常、PCIe/DRM 卡死或任何内核报错，**严禁**执行 `sudo reboot`、`systemctl reboot`、`shutdown -r`、`modprobe -r`、`kill -9`；**必须**执行 `sudo -n /usr/local/sbin/watchdog-hard-reboot` 走主板硬件狗硬复位。
   - **禁止 systemd 关机时停狗**（模板 `scripts/watchdog/`）：`frp-ssh-watchdog.service` 必须设 `DefaultDependencies=no`（确认 `Conflicts=` 与 `Before=` 均为空，不含 `shutdown.target`）；`frp-ssh-watchdog` 收到任何 `SIGTERM`/`SIGINT` **一律禁止写 Magic Close `'V'`**（硬件狗保持 armed 120s，关机卡死必硬复位）；仅人工显式执行 `/usr/local/sbin/frp-ssh-watchdog-disarm`（`SIGUSR2`）才允许 disarm。
   - **开工与收尾卫生核验**：单流 `ninja -j1` 编译，单 GPU 进程独占运行；核验 `systemctl is-active frp-ssh-watchdog == active`、`/sys/class/watchdog/watchdog0/state == active`、`/run/frp-ssh-watchdog.status` `last_probe_ok == true`、双卡 `musaMemGetInfo == 14196/16335 MiB`、无残留 `strata-poly`/`ninja`（远端可用 `/tmp/herd512_r4/arms.py` 的 `arms.admit()` 一键核验）。
4. **性能、质量与治理铁律**：
   - **新开关默认 OFF + fail-closed**；保留 `HERD_MUSA_U3_EXPERTS` 在 `seams.cpp` 的所有 seam 点位；**Item 3（MoE U3/U2 专家量化）禁止**。
   - **质量门与口径**：正式验收须用完整 512-tok（全部 511 间隔）逐槽 `tok/s/slot` 达标（目标 `>=100 tok/s/slot`），不得用合计 `tps2` 冒充单槽达标；不暗降精度、不挑段；开启新量化近似须过 KL 门（`mean KL <= 0.01`, `max KL <= 0.1`, `top-1 >= 0.95`）。
   - **Open-Closed 与定界原则**：绝不在 `AGENTS.md` 写失败主义/投降结论；严格区分**「缺钢铁人（工程未打穿）」**与**「物理/本质」**；只对有第一性原理/实证前置假设的窄命题关闭，不以单特例封杀绕开假设的变种。

---

## 2. 机器资产、模型路径与常用命令

| 主机 | IP / SSH | 硬件 | 角色与当前状态（2026-12-20） |
| :--- | :--- | :--- | :--- |
| 本机 `JYSZ` | `172.24.14.184` | 本地开发机 | 源码主仓 + 新版禁关机停狗 watchdog 已验证绿灯 |
| S80 主战机 `e5-2698b` | `kunweiz@172.24.14.181` | **2× MTT S80 (`mp_21`)**, 128 MPs, `407.75 GB/s/card`, Driver `5.2.0-server` | 主力评测机；**当前待硬重启恢复**（见 §5.1），上线后首件事同步新版 watchdog |
| `e5-2603` | `kunweiz@172.24.26.50` | 辅助节点 | 新版禁关机停狗 watchdog 已验证绿灯 |
| `e5-2699a` | `root@172.24.26.71` | 多卡 RX 6800 (`gfx1030`) | ROCm 分支测机 + 新版禁关机停狗 watchdog 已验证绿灯 |

- **S80 主战模型（`.181`）**：`/home/kunweiz/models/Swift-Qwen4-35B-A3B-UD-Q4_K_XL/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00001-of-00002.gguf`（原生两分片加载）。
- **远端关键路径（`.181`）**：二进制 `/home/kunweiz/PolyStrataHerd/build/musa-mp21/upstream/strata-poly`；统一《西游记》基准脚本与词表 `/tmp/x67_bench/{run_x67_xiyou.py,xiyou_prompts.json,qwen4_bilingual_32k.bin}`（已完整备份于 `~/.cache/herd_tmp_bak/pre_x70_reboot/`）。
- **常用命令与工具协议**：
  ```sh
  # 本地模块回归（交付必跑，须 21/21 PASS）与 CTest
  PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py
  ctest --test-dir build -R herd --output-on-failure

  # 远端单流编译（严禁并发多开）
  ninja -C /home/kunweiz/PolyStrataHerd/build/musa-mp21 -j1 strata-poly

  # ELF 寄存器/SMEM/LMEM 审计（注意无 --json-out，imma_repack.hip 编在 decode.cu.o 中）
  python3 tools/elf_note_audit.py --json /tmp/elf.json --audit <decode.cu.o / gdn_leap.cu.o>

  # 双语 Compact Draft 词表校验与单测（tests/ 非 Python 包，直接运行脚本）
  python3 tools/build_draft_vocab_map.py --verify /tmp/x67_bench/qwen4_bilingual_32k.bin --n-vocab 248320 -k 32768
  python3 tests/build_draft_vocab_map_test.py -v

  # 统一《西游记》512-tok B=2 SOTA 配置核心开关（注意精确拼写）
  # --layer-split 21 --lookup 3
  # HERD_MUSA_DRAFT_VOCAB_MAP=/tmp/x67_bench/qwen4_bilingual_32k.bin HERD_MUSA_DRAFT_VOCAB_K=32768
  # HERD_MUSA_QSA_FP16_KV=1 HERD_MUSA_ROUTER_128CTA=2
  # HERD_MUSA_ROUTER_R2_PREQ=1 HERD_MUSA_MOE_DEDUP_INLINE_ROUTE=1
  ```
- **远端 Tokenizer 加载**：自写脚本 `import strata_tokenizer` 须设 `PYTHONPATH=/home/kunweiz/.cache/uv/archive-v0/qf4TwX48_wHrMcyT:/home/kunweiz/PolyStrataHerd/third_party/upstream/terminal/tools`，并用 `Tokenizer.from_dir("/home/kunweiz/PolyStrataHerd/runtime/qwen4-35b-a3b/tokenizer")`（`__init__` 不接目录串）；或直接读 `/tmp/x67_bench/xiyou_prompts.json`（顶层键 `{"prompts": [s0, s1], "texts": [...]}`，传 `run_arm` 须取 `["prompts"]`，而 `*_toks.json` 值为 `list[str]` 须 `int()` 转换）。

---

## 3. 最终交付状态与当前 SOTA（2026-12-20）

### 3.1 统一《西游记》评书 512-tok B=2 当前 SOTA
- **SOTA 成绩**：**`111.51 tok/s`**（`slot0=54.23 / slot1=55.75 tok/s`，`wall=9.165s`，`st0=11.64 / st1=10.85 / dr=1.31 ms`，`beat=12.39–12.55 ms`，`acc=41–49%`，严格 0-ULP `PREFIX=[511, 511]`）。
- **X69-A 图内 `clock64()` X 光热点剖面（GPU0 21L，`r=2`，净耗时 `~11.41 ms`）**：
  - **`2×GR`**：**`~3.91 ms`（34.1%，9× Roofline）** — 4 launches/GR × 42 = 168 launches/GPU0（`prep_norm_quant` 8 CTA、`down_prequant` 68 CTA、`finish_lo_quant` 2 CTA、`up_gate_mean` 128 CTA）。
  - **`MoE`**：**`~3.05 ms`（26.6%，2.3× Roofline）**。
  - **`GDN`**：**`~2.64 ms`（23.1%，5× Roofline）** — 主核 `leap_q4_gdn_raw_fp16_head32_512_musa_kernel`（`32×512T`，`121V` 1-Cluster）占 GDN ~50–60%。
  - 其余：`QSA attn ~1.01 ms`（8.8%）、`rt ~0.80 ms`（7.0%）；GPU1 另有 `lm_head ~0.93 ms`、MTP `dr ~1.31 ms`。

### 3.2 本轮已完成交付物
1. **Wave X70 两个零回归诊断探针（默认 OFF + fail-closed + 0-atomics + 0-shfl）**：
   - `HERD_MUSA_MTP_TOPK_DIAG=1`（`imma_u4_experts.{hpp,hip}` + `seams.cpp`）：统计 `blk.40` 逐槽与全局精确 `Top-1/2/3/4` 命中率（`[x70-topk-diag]`），不触碰热路径 argmax 核。
   - `HERD_MUSA_PROFILE_GR_GRAPH=1`（`imma_repack.{hpp,hip}` + `seams.cpp`）：图内 1-thread `clock64()` 5-stamp 探针，拆解 `rows==2` 下 `2×GR` 4 个子核精确 µs 占比（`[x70-gr-graph-prof]`）。
   - 验证状态：本地 `verify_modules.py` **21/21 PASS**，`third_party/upstream/` **0 脏行**；已同步 `.181` 并完成单流 `ninja` 编译（`0 errors`），待 `.181` 恢复后直接实测。
2. **Watchdog 禁止关机停狗加固（`scripts/watchdog/`）**：
   - `frp-ssh-watchdog.service` + `frp-ssh-watchdog` + `frp-ssh-watchdog-disarm` 已统一更新，并部署验证于 **本机 `JYSZ`、`172.24.26.50`、`172.24.26.71`**（三机 `DefaultDependencies=no`、`Conflicts=` 空、`svc=active`、`watchdog0=active`、`last_probe_ok=true`）。

---

## 4. `mp_21`（MTT S80）硬件物理法则与正向工程定式

1. **Anti-Broadcast 铁律**：省掉 2-CTA/8-CTA prequant 微核却向 128 CTA 广播 `>=16 KiB` FP32 穿 SLC 会造成大幅负收益（实证 `GR_DOWN_128CTA=1` `-3.72`、`ROUTER_128CTA=1` `-2.28`）。必须保持小核预量化 + 128-CTA 读小激活（`ROUTER_128CTA=2` 净胜 `+0.86 tok/s`）。
2. **三条硬件税（O-23）**：`__shfl_xor/down_sync` 展开为 `MUTEX_LOCK_CLUSTER` + 532 B 隐式 SMEM（换 SMEM 树规约快 `4.35×`）；`__ballot_sync` 展开为 16+ BB 分支树；标准数学库（`powf`/`rsqrtf`/`logf`/`expf`）为软件巨展开，热核用原生 SFU 或按值内联。
3. **三级资源悬崖**：
   - **SMEM**：静态 SMEM + ~532 B 元数据 `<= 3,072 B`（4-Cluster 悬崖）。
   - **VGPR**：256T 核存在 `48V`（4-Cluster）与 `64V`（2-Cluster）两道悬崖；`65V` 直接跌至 1-Cluster。审计 LMEM 必须查 ELF `.note` 的 **`.private_memory_size`**（不是 `.local_memory_size`；`llvm-objdump` 对 `EM_MTGPU` 有屏蔽，用 `tools/elf_note_audit.py`）。
   - **0 全局原子**：热核严禁 `atomicAdd`（即使在死分支也会触发 ~3.65× 性能退化，O-06 曾致 `b2_288` 暴跌 `109.79→60.22`）。
4. **编译器与同步定式**：
   - `mcc -O3` 下严禁同一 `union` 重叠成员传 `__restrict__`；Direct IMMA 双缓冲循环末尾必须无条件更新 `wc=wn; bc=bn` 防 LLVM PHI 爆炸；`mtgpu` 寄存器约束用 `"+R"` 不用 `"+r"`；跨 CTA 等待必带 `clock64()` 超时。
   - **Mystery 2 退出销毁偏序**：`P2P 清理 → GraphExec 销毁 → 静态缓冲释放 → 置空 P2P-touched e->st_ → ~Engine()`。
   - **已验证正向默认/SOTA 开关**：`QSA_FP16_KV=1`（+4.5–4.8% 确定性提速）、`QSA_DIRECT_QGROUPS=1`、`QSA_SHARED_KV2=0`、`ROUTER_128CTA=2`、`ROUTER_R2_PREQ=1`、`MOE_DEDUP_INLINE_ROUTE=1`、Compact 32K 双语词表 `qwen4_bilingual_32k.bin`（`wait_dr` `-0.46 ms`、`+2.60 tok/s`，覆盖西游记输出 `86.89%/87.48%`；不排序 raw prefix 会把中文裁穿至 `33.86%/23.48%`）、Copy∥Compute 异构重叠 `1.23×`。

---

## 5. 失败教训与已证伪清单（完整保留，绝不重踩）

### 5.1 运维与驱动血泪教训
1. **2026-12-20 `.181` 失联事故（最高警戒）**：
   - 触发链：`HERD_MUSA_GDN_VSPLIT_WO=2` 触发 fail-closed `std::abort()` → 内核 `mtgpu: force destroy app memory context` → GPU1 显存池永久泄漏（`musaMemGetInfo` 卡死 `3693/16335 MiB`，即使 `mthreads-gmi` 显示 0 MiB）→ 误执行 `sudo modprobe -r mtgpu` 触发内核 segfault（`exit 139`）→ 又误执行 `sudo reboot` → 旧版 watchdog 未设 `DefaultDependencies=no` 且 `host_is_shutting_down()` 放行 Magic Close `'V'`，systemd 关机直接把硬件狗停掉 → 内核卡死在驱动卸载阶段导致主机永久失联。
   - **铁律沉淀**：(a) **严禁再运行 `HERD_MUSA_GDN_VSPLIT_WO=2`**；(b) 任何带伤状态严禁 `modprobe -r` 和任何软重启，唯一允许 `sudo -n /usr/local/sbin/watchdog-hard-reboot`；(c) 所有机器必须部署新版禁关机停狗 watchdog（`DefaultDependencies=no` + `SIGTERM` 永不写 `'V'`）。
2. **驱动隐藏开关陷阱（O-15）**：`MUSA_MEMCPY_PATH=3` 返回 `rc=801` 假快不拷贝；`=1` 慢至 `708 ms`；`MUSA_GRAPH_USERQ=1` 与 `MUSA_BLOCK_DISTRIBUTION_MODE=0` 破坏 Copy∥Compute 重叠；生产保持默认 0 驱动 env。
3. **非模板化多态劣化默认路径**：X68V2 未模板化的 `MOE_256CTA_LPT` 使默认 OFF 路径回归 **`-8.57 tok/s`**（`110.36→101.79`）；高热核新分支必须用编译期模板参数物理隔离（如 `bool LPT_2TILE = false`）。
4. **跨卡调试与远端 Shell 陷阱**：
   - `MUSA_LAUNCH_BLOCKING=1` 会人为卡死先发的 split `lm_head` 等待，排障时需关 split；远端无 `.git`，不能把 rsync 校验混同为本地 `git status`。
   - 远端查内核日志必须用 `sudo -n dmesg`（非特权 `dmesg` 报 `Operation not permitted` 并产出假 0）。
   - `pgrep`/`pkill -f` 严禁直接匹配整条命令串（会自匹配 `bash -c` 致 self-kill exit 255），须用 `pgrep -x` 或 `[p]attern`。
   - 远端 Python 3.11 通过 SSH heredoc 写脚本时，f-string 内禁止反斜杠转义引号（必报 `SyntaxError`），应改单引号 heredoc 或本地写好再 rsync。

### 5.2 已退役架构路线
- **DFlash-2（正式退役）**：X69 6 臂消融（`xiyou0`, full 248K vocab）证明即使清零全部工程误差（关 6 项 U4 降级 + FP16 KV + raw GGUF head + 上游 BF16 DFlash2），中文高熵零重复评书接受率天花板仅 **`24.5%`**，远输同模型原生单层 MTP（`39.1%`）；B=2 双流实测（`101–106 tok/s`）亦全面败给原生 MTP。**100% 聚焦原生 `blk.40` MTP 路线**。
- **`SYM_TP2=1` / `DP=2`**：PP=2 在 2×S80 上稳定胜出，TP2/DP2 通信/显存/占用均未构成优势。

### 5.3 已证伪的算子/开关/参数（勿重复盲试）
| 开关 / 方案 | 实测结果 | 根因 / 教训 |
| :--- | :--- | :--- |
| `B2_WLEN3=2 + MTP_STEPS=2` | `90.30 tok/s`（`beat 15.93ms`, `st0/st1` 暴涨 `+23–25%`） | `r=3` 整拍代价远超 `1.453→1.502 tok/beat` 收益；上树 MTP 前必须先测 Top-K 命中率并压低 `r=3` 开销 |
| `HERD_MUSA_IMMA_HC=u4` | `109.81 tok/s`（0 提速 + `rep3` 恶化至 `14.2%`） | 权重减半却无提速 → **实锤 `2×GR` 是 launch/barrier/低 MP 受限而非 DRAM 带宽受限** |
| `GR_DOWN_128CTA=1` | `106.93 tok/s`（`-3.72`） | 违背 Anti-Broadcast 铁律（已从源码清理） |
| `GR_FUSE_FINISH_0SHFL=1` | `108.79 tok/s`（`-1.86`） | 负收益（已从源码清理） |
| `ROUTER_128CTA=1` (inline) | `108.37 tok/s`（`-2.28`） | 违背 Anti-Broadcast 铁律（已清理；请用 `=2` preq 版） |
| `GR_64CTA_FUSE=1` / `GR_SINGLEPASS_DOWN=1` / `GR_FUSE_FINISH=1` | 均为负收益 | 跨 VGPR/SMEM 悬崖或低效广播 |
| `HERD_MUSA_MOE_256CTA_LPT=1` | `-0.07 tok/s`（0-ULP 证伪） | 128-SM 上 2-tile LPT 无增益，保持默认 OFF |
| `GDN_INT8_STATE=1` / `GDN_SPLIT_V_2K=2` | 负收益或仅 `+0.15 tok/s` | 两核切分启动与写回开销抵消 2-CTA 并发红利 |
| `HERD_MUSA_GDN_VSPLIT_WO=2` | fail-closed abort + GPU1 泄漏 | **严禁再运行**；仅测 `VSPLIT_WO=4`（128×256T，0-atomics） |
| `HERD_MUSA_U3_EXPERTS` / Item 3 | B=2 慢 `+520–590 µs` | **Item 3 已明令禁止**（仅保留 `seams.cpp` seam 点位） |
| MoE 动态剪枝 `TOPK` / `PROB_THRESH` | KL 质量门 FAIL | 精度不可接受 |
| `GR_U4_ASYM=g128` / `WO_PERHEAD128_R16` / `U3_LMHEAD_R8_16ROW=1` / `DRAFT_BLK40_U4=1` / `QSA_FUSE_MIXED4_PREP=1` | 均慢或精度退化 | 全部保持 OFF |
| `FAST_DF2_G32=1` / `FAST_DF2_GRAPH=1` | `+1.34 ms` / 双流 `-28%` | DFlash-2 已整体退役 |

### 5.4 诊断、评测、KL 口径与静态测试合同避坑
- **BGEN 协议与 Runner 陷阱**：真并发必须发两条 `BGEN <slot> <max_new> <ids>`（两条独立 `GEN` 是串行）；上游输出时序为 `T <id>` → `DONE 1 ...` → `BADM <slot> <goes_on>`（引擎输出，非入站命令）→ `BT <slot> <id>` → `BDONE <slot> <produced> <finish> <ms>`（`produced` 含首 token）。`tools/xiyou_combined512_runner.py` 会剥离调用者导出的 `HERD_`/`MUSA_`/`STRATA_` 环境变量，做开关对比不可靠 shell export。
- **Graph vs Eager 计时陷阱**：`HERD_MUSA_PROFILE_STAGE=3` 走 eager 非图逐层 `cudaEventRecord`（放大约 2.3–2.4×），绝不能当 Graph 真实预算；`HERD_MUSA_PROFILE_GR=1` 在 B=2 图模式下无输出。图内拆账必须用 `HERD_MUSA_PROFILE_STAGE=4`（`[herd-graph-ct]`，须做 `total_ms` 外推自洽校验）与 `HERD_MUSA_PROFILE_GR_GRAPH=1`（`[x70-gr-graph-prof]`）。
- **`poly_logits_dump` 防假绿与 KL 三层定界**：跑 True-IMMA KL 必须显式传 `HERD_MODULES=grouped-moe`（所有 `HERD_MODULE` 默认 `default_enabled=false`，不设则走原生路径产出 KL=0 假绿，须验 `.err` 含全驻留 IMMA 日志）；`HERD_MUSA_QSA_FP16_KV=1` 必配 `HERD_TQ_KV=saw4k4v` 与 `--kv q8_0`；`--eval-from` 必须 `< prompt.size()`，常规用 `--tokens <prompt> --decode <gen>`。相对原生 FP16 参考，`mean_kl=1.474` 中 **缺钢铁人** 为默认 `U4_DENSE/ALL_U4/SHEXP/ROUTER/HC` 降格高精度权重（`+0.991`）+ `lm_head` U4（`+0.103`）；**物理/本质** 为 routed experts `Q4_K/IQ4_XS → 对称 U4` 固有的 `0.380` mean_kl；优化开关间自门控严格 0-ULP（`mean_kl=0.0`）。
- **既有静态测试硬锁定（改 `seams.cpp` 必守）**：(1) 必须保留恰好 **4 处** `std::getenv("HERD_MUSA_U3_EXPERTS")` 且 `want_u3` 保持 `u3_eligible && (... u3_experts_auto ... il < e->n_layer_ ...)` 结构（`x41`/`x43` 测试正则锁定）；(2) 保持 `!dump_blocks_imma(e)` 计数（`x65` 测试锁定，现 8 处）；(3) `stage0`/`stage1` 层循环必须在 `layer_head()` 之后、`moe_shared`/`moe_card` 之前立即执行 `rows_of_ = nullptr; n_rows_of_ = 0;`（`m4d` 测试锁定）。

### 5.5 ROCm (`gfx1030`) TurboQuant 3-bit V 工程边界
- 3-bit V（8-level Lloyd-Max + WHT128 + `alpha_ls`，50 B/128 值）理论上限 SQNR `14.62 dB`（teacher-forced `top-1 10/10, mean KL 0.00320, max 0.01225`），仅作 V 存储格式；K 保持上游分离 `k_codes`/`k_scales`（`kv_rs_=0`，否则关闭 `gemm_q8` 与 `attn_rows` 批处理）。
- `score_` 预算保持 `16<<20` floats（升 512 MiB 挤掉 381 个 expert slot）；逆 WHT 与 `W·V` GEMM 可交换，放循环外一次执行；65k decode 可达 `1.24–1.38×`，512 单流 `1.027×`；225 MiB KV 节省在 65k/262k 下不转化为数百额外 expert slot（实测仅 `+8`）。
- ROCm 评测须留冷却间隔（~45s）并做 `ABBA` 配对（连续多轮会致 `expert_slots` 漂移，偏离基线 `>1%` 即无效）；`rocprofv3` 须发 `QUIT` 正常退出，禁 `SIGTERM`（否则 rocpd 空库）。

---

## 6. 下一棒作战图（`.181` 硬重启上线后立即执行）

1. **Step 0 — 恢复与加固（必做）**：
   - 将本地 `scripts/watchdog/{frp-ssh-watchdog.service,frp-ssh-watchdog,frp-ssh-watchdog-disarm}` 同步部署到 `.181`，核验 `DefaultDependencies=no`、`Conflicts=` 空与三项全绿；
   - 恢复 `cp -a ~/.cache/herd_tmp_bak/pre_x70_reboot/* /tmp/ && mkdir -p /tmp/x70_diag`；
   - 校验双卡 `musaMemGetInfo == 14196/16335 MiB`。
2. **Step 1 — 跑完 Wave X70 四组低成本定靶实测（已编译就绪）**：
   - `X70_gr_graph_prof`（64 tok，`HERD_MUSA_PROFILE_GR_GRAPH=1`）→ 拿到 `2×GR` 4 子核精确 µs 占比；
   - `X70_topk_diag_512`（512 tok，`HERD_MUSA_MTP_TOPK_DIAG=1`）→ 拿到 `blk.40` 真实 Top-1/2/3/4 命中率；
   - `X70_vsplit4_512`（512 tok，`HERD_MUSA_GDN_VSPLIT_WO=4`）→ 验证 GDN WO 切分净收益与 0-ULP；
   - `X70_split22_512`（512 tok，`--layer-split 22`）→ 验证 `st0` vs `st1+dr` 流水线平衡。
3. **Step 2 — 分子分母双线大杠杆冲刺（`>=15%` 级杠杆）**：
   - **分母（缺钢铁人）**：依据 `[x70-gr-graph-prof]` 主刀 `2×GR`（`3.91 ms`，9× Roofline）减少每层 launch 次数并消除 2-CTA/8-CTA 低 MP 占用；同步攻 `GDN`（`2.64 ms`，5× Roofline）`VSPLIT_WO=4` 与主核降 VGPR（`121V → <=64V` 2-Cluster）。
   - **分子（按数据裁决）**：若 `[x70-topk-diag]` 显示 Top-2 相对 Top-1 命中率跃升足够覆盖（经压低后的）`r=3` 成本，则在 4 处锚点落地 1-step Top-2 兄弟树（`parent=[-1,0,0]`）MTP：① `imma_u4_experts.hip` `bi32k` argmax 核每 CTA 输出块内 Top-2（`<15 µs` 零额外权重读）；② `seams_cuda.cpp` RoPE & KV store（row1/row2 均 `pos+1` RoPE、分写 `pos+1`/`pos+2`）；③ `qsa_fp16_musa.hip` 兄弟树 attention mask；④ GDN 状态分支。
