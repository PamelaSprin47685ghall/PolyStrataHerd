# PolyStrataHerd — Agent Handoff & Operating Rules

本文件是 `/home/kunweiz/PolyStrataHerd` 的权威交接文档与工程约束。接手本仓库的下一任 agent 必须先完整阅读本文件及 `.agent/skills/feature-modules/SKILL.md`。

> **防漂移阅读入口（Open-Closed 零 `sorry` 治理规则）**：
> 本仓库在 `2× MTT S80 (mp_21)` 及多端战役中产生的所有优化思潮与黑话代号（「4 条路子」「6 大黑科技/黑魔法」「CDM + 伪硬同步大核 缝合怪」「PREFETCH 跨矩阵数据流水线」「无自旋末班车」「462→405 核瘦身」「Wave F–L 核弹」等）已统一收口于文末 **[§6. 优化思潮与黑话 Open-Closed 总表](#6-优化思潮与黑话-open-closed-总表2026-12-10-2-mtt-s80--qwen4)**。
> - **OPEN 表** = 所有尚未落地、尚未实测、悬案未查清、**或仅测过失败特例但未穷尽变通法/变种**的条目；严禁遗忘或草率关闭。
> - **CLOSED-DELIVERED 表** = 已集成默认开启并有回归门禁的条目；改动时严禁回退。
> - **CLOSED-FALSIFIED 表（零 `sorry` 铁律）** = **仅允许收录具备显式、无 `sorry`、可追溯至第一性原理（代数恒等式、物理带宽/通信下界、鸽巢/Little's Law、调度偏斜死锁构造或硬件 ISA 指令级包含关系）严格数学证明的窄命题**；且关闭范围严格限定于证明前置假设，**绝不允许用“随便试了一个版本不行”封杀绕开该假设的变通法与变种**。

**收工交接（2026-12-19）**：最新状态先读 **[§7.28 Wave X49–X55 DFlash-2 根因修复与 Open-Closed 收口（2026-12-19）](#728-wave-x49x55-dflash-2-根因修复与-open-closed-收口2026-12-19)**（`origin/main` 已推 **`375f9e7`**）。DFlash-2 Bug #1（`attn_mix` tap 特征源）、Bug #2/#4/#4B/#4C/#6A/#16（`seams.cpp` 同步/生命周期/solo+BGEN 0 毒化）与 Bug #7（全 SFU + 融合）已修复并经远端 `c746259f…` 实证（**单流 `B=1` `code 90.48 / math 80.45 tok/s` 大幅领先**；但**同二进制双流 `B=2` 原生 `MTP --lookup 0` `143.43 / 125.70 tok/s` 仍稳赢 `DF2_DUAL` `101.37–106.56` 与 `--lookup 3 + SUFFIX` `135.69 / 121.62`**）。`HERD_MUSA_FAST_DF2_G32`、`HERD_MUSA_FAST_DF2_GRAPH` 与 `HERD_MUSA_DF2_DUAL` 均保持默认 **OFF (`0`)**。远端 `172.24.14.181` GPU1 当前处于 `4482/16335 MiB` 显存泄漏态，**下次上机前必须先执行 `sudo /usr/local/sbin/watchdog-hard-reboot`**。§7.23 完整 512 一致性（idx 7/29/4）、双流逐槽性能门与 ELF PASS2 206 项债务判定仍未变。

**历史交接（2026-12-17）**：见 **[§7.27 Wave X44 续接点](#727-wave-x44-收工交接2026-12-17)**。最近完整 512 是 §7.23 的 `f6d37168…`，不是当时构建的 `2fb44a25…`。双流逐槽性能、逐 token 一致性和 ELF 全表审计均未通过；DF2 双槽保持默认关闭。

**最近一次真机记录（2026-12-17，§7.26 账本）**：见文末 **[§7.26 Wave X44 kDirectSplit1 去 priv=64 构建、ELF 复验与短门 smoke 账本（2026-12-17）](#726-wave-x44-kdirectsplit1-去-priv64-构建elf-复验与短门-smoke-账本2026-12-17)**（§7.19–§7.25 账本不变）。远端二进制现写 **`2fb44a2561bb306619a20c118a1f8323`**（仅同步 `attention_overhaul.hip` `6bc85ac6c74879f79d2fbb232bbe6696` + 恰一次 ninja，`BUILD_RC=0`/28s）；五对象 ELF 复验 PASS1 `RC=0` 共 1166 核、PASS2 `RC=1` 红项仍在（`AUDIT_FAIL` 212→206），6 枚 `kDirectSplit1`（`QsaFuseModeE1`）核全部实现 `priv 64→0` 且 VGPR 各降 31（`100..110→69..79`），`attention_overhaul.hip.o` 剩余 2 枚 `PRIV!=0` 核实证为 `gemm_saw4_keys_imma_musa_kernel`（64）与 `ov_score_fast`（256）；另有 6 个 `256t_dual` 实例均 `priv=0`；warmup16 GEN8 短门 smoke 通过（`rc=0`，前缀逐字一致）。完整 512 一致性 FAIL、双流逐槽性能 FAIL 与 ELF PASS2 红项判定仍按 §7.23 不变，本轮未在新二进制重跑完整 512，不得改判通过。DF2 双槽拍环仅本地静态合同绿，真机双流未验，不得预写。顶部同步方式：本条为当前快照，上一条 `02bbbf1f16640747be648c36a23936c1` 自此为历史口径（§7.25 原文与 §7.20.1 lineage 不变）。
**历史快照（2026-12-17，§7.25 账本）**：见文末 **[§7.25 Wave X44 六臂矩阵与 xn checksum 终判 H-a（2026-12-17）](#725-wave-x44-六臂矩阵与-xn-checksum-终判-h-a2026-12-17)**（§7.19–§7.24 账本不变）。远端二进制现写 **`02bbbf1f16640747be648c36a23936c1`**（仅同步 `seams.cpp` `0816c9511a2a7a31f99b3f14e20b4b39` + 恰一次 ninja，`BUILD_RC=0`/40s）；`e8b575ad` 六臂矩阵已排除 `WO_PERHEAD128=0` / `DRAFT_GRAPH=0` / `--no-graphs` 为唯一翻转源，`02bbbf1f` X1/X2 带 `xn_` checksum 复跑已终判 **H-a 成立**（window 行、MTP-eval 行与 ND-eval 行在进入 tail/单行 `lin` 之前 `xn_` 输入行均已分叉），算子级根因仍未定。完整 512 一致性 FAIL、双流逐槽性能 FAIL 与 ELF PASS2 红项判定仍按 §7.23 不变，本轮未在新二进制重跑完整 512 与 ELF 两遍审计，不得改判通过。DF2 双槽拍环仅本地静态合同绿，真机双流未验，不得预写。顶部同步方式：本条为当前快照，上一条 `e8b575ad920fa156005ca2e6e48e524a` 自此为历史口径（§7.24 原文与 §7.20.1 lineage 不变）。
**历史快照（2026-12-17，§7.24 账本）**：见文末 **[§7.24 Wave X44 POS295 分支标记鉴别与 row1 物理行终判（2026-12-17）](#724-wave-x44-pos295-分支标记鉴别与-row1-物理行终判2026-12-17)**（§7.19–§7.23 账本不变）。远端二进制现写 **`e8b575ad920fa156005ca2e6e48e524a`**（仅同步 `seams.cpp` `fb96a9c617cb504806847a1e7b0a5f4b` + 恰一次 ninja，`BUILD_RC=0`/40s）；POS295 带标记三臂已终判 row1 为 window 尾行、紧随 eval 行重预测同一 idx7 后被 diag 提交采用，根因仅收窄至 split lm_head fused 路径下 window/eval 的 `xn_` 行不一致，算子级根因未定。完整 512 一致性 FAIL、双流逐槽性能 FAIL 与 ELF PASS2 红项判定仍按 §7.23 不变，本轮未在新二进制重跑完整 512，不得改判通过。DF2 双槽拍环仅本地静态合同绿，真机双流未验，不得预写。顶部同步方式：本条为当前快照，上一条 `f6d3716871423fd9a9131b763a3a1ad2` 自此为历史口径（§7.23 原文与 §7.20.1 lineage 不变）。
**历史快照（2026-12-17，§7.23 账本）**：见文末 **[§7.23 Wave X44 远端构建、ELF 与 512 完整口径账本（2026-12-17）](#723-wave-x44-远端构建elf-与-512-完整口径账本2026-12-17)**（§7.19–§7.22 账本不变）。远端二进制现写 **`f6d3716871423fd9a9131b763a3a1ad2`**（单 ninja `BUILD_RC=0`/155s）；ELF PASS1 RC=0 共 1166 核、PASS2 RC=1 红项仍在；完整 512 计数完整（`COMPLETE_COUNTS=[512,512,512]`）但 `FULL_MATCH` 三段仍分叉（idx 7/29/4）且双流逐槽 <100 tok/s，一致性与性能门均失败，细节见 §7.23。DF2 双槽拍环仅本地静态合同绿，真机双流未验，不得预写。顶部同步方式：本条为当前快照，上一条 `1d1c4825634fc78dd0b3492264cda591` 自此为历史口径（§7.22 原文与 §7.20.1 lineage 不变）。
**历史快照（2026-12-17，§7.22 账本；§7.21 部分账本不变）**：见文末 **[§7.22 POS30 鉴别、draftvocab512 失败与 ELF Step0 账本（2026-12-17）](#722-pos30-鉴别draftvocab512-失败与-elf-step0-账本2026-12-17)**（§7.20 首轮与 §7.21 第二轮账本不变）。远端二进制现写 **`1d1c4825634fc78dd0b3492264cda591`**；该二进制**含** sampler 修复 `seams.cpp` `5f68e62e0666f8bc2728e70020dbada2`、**不含** D1 `imma_u4_experts.hip` `c0bef1ddc710bdce0b861e4aa29be399`/DF2 拍环。POS30 鉴别、draftvocab512 失败、ELF Step0 与本地合同收割见 §7.22.1–§7.22.4；DF2 拍环结果待集成后补（§7.22.5），不得预写。顶部同步方式：本条为当前快照时上一条 `663e631122067c70ae2d8db386cf2145` 为历史口径（§7.20.1 lineage 与 §7.21 原文不变）；本历史条目中的 `1d1c4825…` 已被上条 `f6d37168…` 取代，不再代表当前远端二进制。
**历史快照（2026-12-17，第二集成轮 + 本地落盘结算；§7.21 部分账本）**：见文末 **[§7.21 第二集成轮与本地落盘结算（部分账本）（2026-12-17）](#721-第二集成轮与本地落盘结算部分账本2026-12-17)**（§7.20 首轮账本不变）。远端二进制现写 **`663e631122067c70ae2d8db386cf2145`**（由 `e405c8bdbe106224dd200944942c7761` 经第二集成轮单文件组同步 + 恰一次 ninja，`BUILD_RC=0`）；该二进制**不含**本地采样修复 `seams.cpp` `5f68e62e0666f8bc2728e70020dbada2` 与 D1 `imma_u4_experts.hip` `c0bef1ddc710bdce0b861e4aa29be399`（二者仅本地，未同步远端、未重链、未验真机）。top2 采样复测与 DF2 beatloop 仍未结算（§7.21.5），不得预写其结果。本历史条目中的 `663e6311…` 已被上条 `1d1c4825…` 取代，不再代表当前远端二进制。
**历史快照（2026-12-17，eh Pad 修复 + 512 首跑 + ELF 审计）**：见文末 **[§7.19 eh Pad 修复、512 首跑与 ELF 审计账本（2026-12-17）](#719-eh-pad-修复512-首跑与-elf-审计账本2026-12-17)**。远端二进制已更新为 **`097d6435bb5b3b27bf80dc05fc761bf6`**（取代下方历史快照中「`a2af15d8` 尚未重链」口径，§7.12 正文保留不改）；512 首跑计数完整性完成但性能门与逐 token 一致性均失败，ELF 全表两层债务仍在（§7.19）。本历史条目中的 `097d6435…` 已被上条 `e405c8bd…` 取代，不再代表当前远端二进制。
**历史快照（2026-12-14 晚，Wave X1 源码落盘 + 三条 `mp_21` 硬件定律 + 单卡 `DP=2` 翻案）**：见文末 **[§7.12 本轮 Wave X1 落盘、`mp_21` 三条硬件定律与单卡 `DP=2` 翻案](#712-本轮2026-12-14-晚wave-x1-落盘mp_21-三条硬件定律与单卡-dp2-翻案)**。此前基线见 **§7.11**（Wave CDM-11 → CDM-15）与 **§7.10**（`HERD_MUSA_SYM_TP2=1` 全精度闭环）。（本历史条目下一句「远端生产二进制仍是 `a2af15d8`…尚未重链」为 2026-12-14 时点口径，已被上条 `097d6435…` 取代，不再代表当前远端二进制。）
> （历史快照原文，2026-12-14 时点）**本条快照一句话**：远端生产二进制仍是 **`a2af15d8`（16:50 编，不含 Wave X1）**，默认口径 `b2_288 ≈ 118–125` / `b2_1280 ≈ 115–123` / `g1 ≈ 65–70 tok/s` 未变；Wave X1（`mp_21` 原生 SFU + 0-Ballot TopK + `FIXED_ROWS=1..4` + `prequant_gdn_conv_rN<3,4>`）**已在本地全绿并同步到远端 4 个 `.o`，但 `strata-poly` 尚未重链**，必须补一次 `cmake --build` 再跑真机 A/B（§7.12.5、§7.12.6）。`third_party/upstream` 仍 0 脏行。
> **待办（按杠杆从大到小）**：① `a2af15d8` 的 **`b2_2200` 2.02× 回归**已二分锁定在 `q4_qsa_topk` 的 `__ballot_sync`，本地已重写为 0-Ballot SMEM 直方图，待真机确认（§7.12.6）——**诊断范围以 §7.21.2 ELF 第二轮对账为当前口径**：该回归的 ballot 归因数字不变，本条只加范围限定，不改原数字；② **Wave X2**：清剿全仓 **1,193 处 `__shfl_*`**（`mp_21` 上是 `MUTEX_LOCK_CLUSTER`+512 B 隐式 LMEM，实测换 SMEM 树规约 **4.35×**）与残余 5 处 `__ballot_sync`（§7.12.1、§7.12.7）——**清剿范围限定**：§7.21.2 第二轮 ELF 已对账各对象 PRIV/SMEM/ATOM/cliff/UNKNOWN 与 VGPR>64/>48 新总数，Wave X2 靶点以该新账为准（Tier-1 EH 五核硬过不变），①②原数字不改；③ **Wave X3**：破 `wlen=2` 墙（`--draft-vocab 32768` 已实测 `dr 1668→1405 µs` 且输出逐 token 一致）。
> **已作废的历史结论**：§7.11.8 第 2 条「`__low2float/__half2float` 是软件循环」**已证伪**，见 §7.11.8 更正框与 §7.12.3。

当前构建与接手入口见 [HANDOFF.md](HANDOFF.md)。只使用根目录
`cmake --preset wip-sage`，操作历史里的旧构建目录、历史零模块镜像
和独立回放构建命令均只是证据来源，不是本分支的可选编译配置。

---

## 1. 硬性红线（绝不可违背）

1. **一字不改上游**：`third_party/upstream` 是只读 git submodule（`https://github.com/simplexai-labs/PolyStrata`，pinned @ `d62dfacbe185dfbb447e79c5fb1091ae189afc64`）。禁止对其做任何源码编辑或本地提交；每次交付前必须确认 `git -C third_party/upstream status --porcelain` 输出为空。
2. **四层无环架构**（详见 `cmake/HerdFeatureModule.cmake` 与 `.agent/skills/feature-modules/SKILL.md`）：
   - **L0**：`third_party/upstream/engine` + `Dobby`（`FetchContent` 固定 `5dfc8546954ce3b3198132ab13fddb89ee92cdd7` + `tools/patch-dobby.sh`）
   - **L1**：`modules/`（当前 v1 预留，纯库层，不得依赖 L2）
   - **L2**：`features/`（`features/core` 零上游头文件依赖；新增优化均作为独立 `features/<name>/` 功能模块，通过 `herd_declare_feature(...)` 统一声明开关、源码、依赖、测试与 `HOOK_UPSTREAM_TUS`）
   - **L3**：最终可执行产品通过 `herd_attach_features(<executable>)` 显式挂载（当前挂载 `strata-poly` 与 `strata`；严禁挂载到 `STATIC`/`OBJECT` 库，严禁创建 `herd::features` INTERFACE 聚合目标）
3. **7 道 Chesterton 栅栏（禁止“顺手简化”）**：
   - 只靠 linker section 生效的模块必须用 `OBJECT` 库，绝不用 `STATIC`（无符号引用会被链接器裁掉）。
   - 描述符节使用 `[1]` 数组 + `aligned(8)` + null anchor + `HERD_ATTR_RETAIN`。
   - 全进程唯一 `constructor(102)` 安装器；严禁放回 `constructor(101)` 注册器。
   - 内核使用无动态初始化的 `std::atomic<bool>` 自旋锁，严禁命名空间 `std::mutex`。
   - 上游 hook 编译选项（`-fno-inline -fpatchable-function-entry=16`）按 TU 属主目录施加（`herd_apply_upstream_hook_flags`）。
   - `herd_declare_feature` / `herd_add_test` 必填参数必须用 `DEFINED` 与空串判断，禁止 `if(NOT VAR)`（合法 `DEFAULT OFF` 会误报）。
   - 未解析到的目标符号或未知 module owner 必须 fail-closed（`abort` 或具名拒绝），禁止静默 no-op。
4. **精度与验收规矩**：
   - v1 为**零补丁官方基线**（不声明任何补丁 feature，二进制仅含 null anchor，`HERD_SEAM_TRACE=1` 必须打印 `[herd] no seams in this image; nothing to install`）。
   - 模块关闭（`HERD_MODULES=none` 或禁用该模块）时不得安装或走该模块的补丁路径，以官方零补丁版为对照。逐位一致是强诊断证据，不是通用验收门槛。只接受有依据、在事先规定容差内的非故意数值差异；如有差异，先记录、调查并排除错误路径。
   - 模块开启时按事先规定的数值门槛验收（如 KL 散度与 top-1 一致率）。事先声明的量化方案可评估其自然近似误差；不得为了速度或达标而暗中降精度、跳过必要计算、修改或挑选输出、隐瞒失败，或在看到结果后放宽门槛。模型、输入、实际配置、执行路径与输出完整性仍须严格核对。
   - **精度不阻塞开发**：在正确输入、正确执行路径和完整计算下，浮点舍入、规约顺序和已声明的量化近似可以让结果产生差异。按预先规定的容差评价；超线如实记为质量未通过，但不暂停独立模块的开发、接入或工程验证，也不为单一参数反复调优。
   - **错误不可交付**：违反算法或接口约定、错误的输入/权重/路径、因果泄漏、越界、未提交数据可见、错误回退、丢行、非有限结果或证据错配均不是可接受的精度差。已知错误应修复并回归验证，或明确禁用、隔离该路径；未经验证的功能不得当成已验收交付。质量红项亦不得冒充质量通过、整体通过或生产就绪。
   - 需要正式性能验收时，必须采用完整口径（单流及双并发各 512 token、全部 511 个 token 间隔，不挑段、不剪冷启动）。观察和微基准可定位问题，不冒充完整性能验收。
5. **异步长程工程规矩**：
   - **验证按观察 → 微基准 → 全量的顺序升级**：先读现有日志、追踪记录、计数器、已验证产物和源码，核对版本、配置、输入及路径。已有证据能回答就不重跑；不能回答时才设计最小的单变量微基准或定向回归，保留可复用结果，只补跑缺失或失效的那一支。
   - **全量只作兜底**：仅在前两步无法裁决跨模块问题或正式验收必须覆盖完整口径时才跑。启动前写清待验证问题、现有证据为何不够、最小必要范围及通过条件。无新假设或证据缺口，不重复运行，也不把全量当作例行诊断。
   - **先交付，后调优**：先封存并验收正确、可复现的交付范围，不等低价值调优。只有净收益不明、预期收益不足或已证实更慢才列为 defer；需要交付的路径有安全接入缺口就修复并复验，不以安全缺口作为 defer 理由，也不带错启用。
   - **功能须集成才计交付**：隔离参考、实验镜像、测试通过、仅注册模块名称都不能算交付。需从正常引擎入口在声明范围内选择启用真实功能，并定向验证启用命中与关闭原路径；单独记录默认启用、质量和性能验收是否通过。
   - **合并互不污染的实验臂**：不限制每次只验证一个问题。优先用覆盖矩阵和组合设计共同验证多个假设，显式覆盖高风险交互；在保持对照可解释、隔离可写状态的条件下，共享载模、固定前缀和已验证对照。失败后只补能解开混杂的最小组合。
   - 编译、回归和 GPU 长测以异步任务执行。启动时记录验收条件、退出状态、日志和产物位置；优先用完成通知，无通知时安排一次合适的验收回查。禁止为看进度频繁轮询，也不阻塞等待机器。
   - 提前安排互不依赖的并行工作。机器忙时优先做静态查错、设计与实现对照、故障和边界反例、正确性证明及数值误差界；审查不争抢在跑任务所需的资源。无现成事项时主动检查假设、边界和证据链。
   - SAW 长上下文、BFLA 预填充、HachiWare 与 LeapQuant 是四条交付主线。并行推进独立的接入里程碑，每条单独留下代码和验证证据，不能让所有工作排队等一个模块。
   - 收到完成信号或到验收点再核对真实退出状态和产物。分别记录已证明的性质及其假设、测试覆盖和未验证的缺口；只有结果或阻塞值得用户注意时才汇报。
6. **测试机 Watchdog 准入与带伤硬复位红线（绝不可违背）**：
   - **任何带伤重启必须走 watchdog 硬关，绝不得走软关**：一旦机器处于带伤状态（包括但不限于 GPU 驱动异常、内核态显存泄漏、驱动模块 oops / 引用计数异常如 `mtgpu(OE-)`、PCIe/DRM 卡死或任何内核态报错），**严禁执行任何软关机/软重启或驱动卸载命令**（禁止 `sudo reboot`、`systemctl reboot`、`shutdown -r`、`modprobe -r` 等会走内核优雅卸载流程导致永久卡死失联的操作）；必须执行 `sudo /usr/local/sbin/watchdog-hard-reboot` 走 **watchdog 硬关 / 硬复位**（在 `sync` 落盘后直接收紧硬件 watchdog 超时至 5s 并停止喂狗，不写 Magic Close `'V'`，强制主板硬件复位，绝不依赖正常关机驱动卸载路径）。
   - **任何机器在工作之前必须先设置并核验好 watchdog 监控 `frp` 连接状态**：在对任何本地或远端测试机开展编译、调试、长测或驱动操作**之前**，必须先部署并启用 `frp-ssh-watchdog.service`（模板位于 `scripts/watchdog/`），使用真实硬件 watchdog（如 `sp5100_tco` / `iTCO_wdt`）持续每 30s 探测能否通过 **`ssh + frp`（带 `SO_MARK=1` 绕过 TUN + 随机 nonce 自证主机身份）连上自己**；若持续无法连通，则 **10 分钟（600s）后自动收紧硬件超时并停止喂狗触发硬复位**。开工前须核验 `systemctl is-active frp-ssh-watchdog`、`/sys/class/watchdog/watchdog0/state == active` 及 `/run/frp-ssh-watchdog.status` 中 `last_probe_ok == true` 后方可作业。

---

## 2. 本机硬件、模型资产与已知陷阱

### 硬件与工具链
- **GPU**：1 × AMD RX 6800（Navi21，`gfx1030`，16 GiB / 15.99 GiB VRAM，512 GB/s，wave32，无 MFMA/WMMA，hipBLASLt 无 gfx1030 核）
- **CPU**：Intel Xeon E5-2603（4 核 1.80 GHz，单 socket）
- **ROCm**：`/opt/rocm/core-10.2`（HIP 7.17 + AMD clang 24；CMake 配置位于 `/opt/rocm/core-10.2/lib/cmake/{hip,hipblas,rocblas}`）；另装有 `/opt/rocm-7.2.4`
- **构建与剖析**：CMake 4.2.3、Ninja 1.13.2、GCC 15.2.0、Python 3.14.4、`rocprofv3`、`rocprof-sys-run`、`amd-smi`

### 目标模型
- **权重文件**：`/home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf`（14,841,232,768 B ≈ 13.822 GiB；来源 `Heitor0408/SAGE-A1P5-DERISKED-GSQ-RCO-GGUF`）
- **架构**：`qwen35moe`（Qwen3.6-35B-A3B → Sage-A1.5），40 层混合架构 = **10 层 Full Attention GQA**（`head_dim=256`, `kv_heads=2`，每 token `q8_0` KV 仅 544 B/行）+ **30 层 Gated-DeltaNet Linear Attention**；256 路由专家 top-8 + 1 共享专家；vocab `248320`（`bos=248044`, `eos=248046`）。
- **量化构成**（733 张量，`strata-poly` 全部支持）：`Q8_0` 311（骨干锁定）、`F32` 301（norm/ssm/router）、`IQ3_XXS` 75、`IQ3_S` 26、`Q2_K` 15、`IQ2_S` 2、`IQ2_XS` 2、`Q5_K` 1。
- **0 MTP 张量**：转换前已刻意剥离 `model-mtp.safetensors`（省 ~1.5 GiB）；`strata-poly` 原生无需 MTP 权重即可运行，并自带轻量草稿预测。
- **离线 Tokenizer**：已由上游脚本从 GGUF 离线提取并校验通过（16/16 往返 0 失败），存放于 `runtime/sage-a1p5/tokenizer`（`/runtime/` 已在 `.gitignore` 中忽略，可随时重建）：
  ```sh
  PYTHONPATH=third_party/upstream/terminal python3 third_party/upstream/terminal/tools/strata_tokenizer.py \
      --gguf /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
      --out runtime/sage-a1p5 --check
  ```

### 已踩过的坑（务必注意）
1. **`/dev/kfd` 权限陷阱**：`/dev/kfd` 与 `/dev/dri/renderD128` 属 `root:render`，非特权子 shell 直接运行 GPU 二进制无法打开设备。本机必须通过 `sudo -n -u kunweiz` 启动（并显式保留 `ROCM_PATH=/opt/rocm/core-10.2`、`LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib`、`HIP_VISIBLE_DEVICES=0`），启动后检查 `/sys/class/drm/card1/device/mem_info_vram_used` 应升至 ~15 GiB（空闲基线约 102 MB）。
2. **`CMAKE_HIP_ARCHITECTURES=gfx1030` 必填**：上游 `hip_backend.cmake` 在为空时强制默认 `gfx1100`，编出的二进制会在 RX 6800 上被运行时拒载。根 `CMakeLists.txt` 已设默认 `gfx1030` 并自动探测 ROCm CMake prefix。
3. **`STRATA_BUILD_TESTS=OFF`**：上游测试集包含大量 `.cu` 单元，完整构建耗时极长；日常构建只编 `strata-poly` 与 `herd` 测试目标。
4. **Dobby 补丁双文件**：`tools/patch-dobby.sh` 相对调用同目录 `tools/patch-dobby-process-map.py`，缺一不可。若需离线复用已打补丁的 Dobby 源码树，可传 `-DFETCHCONTENT_SOURCE_DIR_DOBBY=$PWD/build/_deps/dobby-src`（会跳过 `PATCH_COMMAND`）。
5. **服务前端协议与参数**：
   - `strata-poly --serve` 走 stdin/stdout 行协议（`GEN <max_new> <id,id,...>`），**不是** HTTP 服务器；OpenAI/Anthropic HTTP 接口由纯标准库前端 `third_party/upstream/terminal/serve/server.py` 提供（仅 `strata_tokenizer.py` 依赖已安装的 `regex` 包）。
   - `server.py` 启动参数必须传 `--engine strata`（不是 `--engine poly`）；前端通过配置 JSON 中 `exe` 文件名 `strata-poly` 自动识别 poly 引擎。
6. **冷启动加载耗时 ~152–155 s**：`server.py` 启动时会触发 `oomd_pacer` 清理 15 GB 文件页缓存再装载 10,240 个专家至显存，实测需要约 152–155 秒进入 `/health` 200 就绪态。等待轮询超时至少留 200 秒，**不要误判为卡死**。
7. **`herd-probe` 的 GCC IPA 坑（已修复，勿回退）**：`features/core/probes/herd_smoke_seams.cpp` 里的 stand-in 函数必须保留 `extern "C"`、足够大的非空函数体（供 near-branch trampoline 重定位）、`std::atomic<std::size_t>` 跨边界变量，以及通过 `volatile` 函数指针调用（防止同 TU 下 GCC IPA 将常量返回值折叠掉）。

---

## 3. 常用命令速查

### 配置、编译与验证
```sh
cmake --preset wip-sage
cmake --build --preset wip-sage
cmake --build build/wip-sage --target herd-module-loader-test herd-registry-test herd-orphan-seam-test herd-probe -j4
ctest --test-dir build/wip-sage -R '^herd\.(module_loader|seams|registry|orphan_seam)$' --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py   # 应 18/18 PASS

readelf -S build/wip-sage/upstream/strata-poly | grep -E 'herd_modules|herd_seams'
HERD_SEAM_TRACE=1 ./build/wip-sage/upstream/strata-poly --help | head -5
```

### 服务启停与检查
```sh
# 后台启动（默认读取 configs/strata-sage-a1p5.json，监听 127.0.0.1:8080）
setsid nohup sudo -n -u kunweiz /home/kunweiz/PolyStrataHerd/scripts/serve-sage-a1p5.sh \
    > /tmp/sage-serve.log 2>&1 < /dev/null &

# 检查状态与接口
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models
cat /sys/class/drm/card1/device/mem_info_vram_used
tail -20 /tmp/sage-poly-engine.log

# 停止服务
pkill -TERM -f 'serve/server.py'; sleep 3; pkill -9 -f 'strata-poly' 2>/dev/null || true
```

---

## 4. 当前交付状态与实测基线（2026-11-28）

### KV 布局开关 HERD_TQ_KV（2026-11-28，反截持）

`--kv` 的取值表在上游 `main.cpp:2161-2166` 硬编码（六个字面量，未知值 exit 2），L2 无法新增取值。因此缓存布局由模块自己的环境变量声明，`--kv q8_0` 恢复上游语义：

| `HERD_MODULES` | `HERD_TQ_KV` | 行为 |
|---|---|---|
| `turboquant-kv` | 未设 / `none` | `register_seams()` 返回 **0**，一条 seam 不装，打印 `HERD_TQ_KV unset; 0 seams live (upstream q8_0 unchanged)`，输出与 `HERD_MODULES=none` **逐位相同** |
| `turboquant-kv` | `turbo3v` | 基础 11 条 seam；K=Q8_0（544 B/行）+ V=Turbo3（200 B/行），整行 **744 B**（历史布局） |
| `turboquant-kv` | `turbo4k3v` | 基础 11 条 seam；K=Turbo4（264 B/行，66 B/128 值块）+ V=Turbo3，整行 **464 B** |
| `turboquant-kv` | `saw4k4v` | 基础 11 条 seam；K/V 均为 4-bit，整行 **528 B** |
| `turboquant-kv` | 其他任意值 | `preflight()` 里 `abort()`，任何 seam 安装之前 fail-closed |

seam 数随配置和版本变化：当前未启用为 0、基础为 11，BFLA 增至 13，Hachi 增至 14；旧版本可能显示 12，不能固定断言单一数量。

上游原生 `q8_0` 为 **1088 B/行**（544×2）。跨布局缓存恢复**无需自建 tag**：`conversations.hpp` 的 `read_start()` 比较 `Saved.row_bytes` 与 `Engine::row_bytes()`，`main.cpp` 又把同一行宽写进文件期望值，三种布局行宽（1088/744/464）永不相等 ⇒ 必然 `Restored::other`。也**不能**在 payload 里写 tag：`conversations.hpp` 按 `per * row` 分配、只写 `m * row` 字节，额外 8 字节要么是堆溢出、要么是截断尾巴。

`scripts/serve-sage-a1p5.sh` 默认选择 `turboquant-kv` 和 `HERD_TQ_KV=turbo4k3v`。`configs/strata-sage-a1p5.json` 的 `exe` 是 `build/wip-sage/upstream/strata-poly`，args 为 `--max-context 524288 --batch 2 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`；该上限不是满载容量的实测保证。

### Turbo4 K 实现与验收（2026-11-28）

数学基础：Turbo3/Turbo4 的合成算子 `T = (1/√128)·D_s1·H·D_s2` 正交（`T = Tᵀ`，`TᵀT = I`），且已存的缩放是最小二乘 `alpha`（已吸收行范数），所以 `q·k = (Tᵀq)·(Tᵀk)`：**K 存旋转域，只对 query 旋转一次，永不对 key 逆旋转**。于是：

- `features/turboquant-kv/{include/turbo4_gpu.hpp,src/turbo4.hip}`：`Block{__half alpha; uint8_t qs[64]}` = **66 B/128 值**，4-bit 索引**低半字节在前**，16 级 Lloyd-Max 码本逐字取自 commit `980f040`（SQNR 20.18 dB，小值端非对称，**禁止重算**）；`store_key` / `store_key_rows` / `rotate_query` / `gather`。
- `src/gemm_turbo4.cuh`：`gemm_turbo4_keys` 是 `gemm_q8<true>` 的 **SCORES 方向**（`S[n][m] = α·Σ_k K[row0+m][g·dim+k]·Q[n][k]`，`M=keys,N=cols,K=dim`）；写成 values 方向会静默转置。
- `src/attention_overhaul.hip`：`ov_centroids4` / `ov_unpack4` / `k_row_bytes` 及 `ov_score_fast`、`ov_split_core`、`ov_split`、`ov_launch_split`、`attend_split_k_decode`、`attend_seqs_turbo3`、`attend_prefill_turbo3` 全部消费 `k_turbo4`；prefill 在 `qg32` 上 `rotate_query` 后走 `launch_gemm_turbo4_keys`；`>4096` 融合门保持 `!k_turbo4` 时原样。
- `src/seams.cpp`：`alloc_caches`（K 单块 264 B，`k_scales=nullptr`）、`attn_store`、`run_attn`（**`n < kStageRows` 时必须 `rotate_query(e->q_)`**，这是曾经的致命缺陷）、`attn_rows` 快/慢两路、`card_row_bytes`、`save/load_card_rows`（K 段按 264 B 步长、跳过 scales、层条件统一为 `!b.gdn && e->runs(il)`）。
- `attention.hip` 的 `resident_scores` / `resident_fused_split` **不参与生产**（`attend()` 只被 `tests/turbo3_attention_test.cpp` 调用），其 Turbo4 分支已删除，勿再引用。

历史实测（当时的 Turbo 构建二进制，非当前 `build/wip-sage`，真实 tokenizer prompt，`--batch 2 --max-context 262144 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`）：

| 指标 | `turbo3v` | `turbo4k3v` |
|---|---:|---:|
| teacher-forced mean KL（vs `none`，9 样本） | 0.00215 | **0.00302**（门槛 ≤0.01，PASS） |
| max KL | 0.00674 | **0.01017**（≤0.1，PASS） |
| top-1 一致 | 9/9 | **9/9**（≥0.95，PASS） |
| 单流 512 decode (tok/s) | 81.14 | **79.34**（−2.2%） |
| 2500-tok prefill (tok/s) | 2261.6 | 2264.7（+0.1%） |
| 双并发合计 2×512 (tok/s) | 75.93 | **73.55**（−3.1%） |
| 512-token `uniq` | 227 | 218（无退化） |
| 加载后 VRAM | 15399 MiB | 15391 MiB |

- `first8` 与 `turbo3v` **逐位相同**；`ctest -R 'turbo3|turbo4'` **4/4 PASS**；`tools/verify_modules.py` **14/18**（与基线一致）。
- 仅 K 用 Turbo4、V 回 Q8（`HERD_TURBOQUANT_DIAG_Q8=1`）时 mean KL 0.00122 / max 0.00460 / top-1 9/9，说明 K/V 误差近似可加、无交互故障。
- **262144 满载下的 ~700 MiB 显存收益未实测**（512 token 下 KV 池懒分配，与 `turbo3v` 仅差 8 MiB）；短序列 decode 代价 −2%~−3%。生产默认已切到 `turbo4k3v`（每 token 每层 464 B vs `turbo3v` 744 B，长上下文 batch 上限高约 1.6 倍，这是切换的理由）；若实测满载吞吐不如 `turbo3v`，回退方式是一行 `HERD_TQ_KV=turbo3v`。
- 测量卫生：本 shell 曾残留 `HERD_TURBOQUANT_DIAG_Q8=1`，它会使 `--batch > 0` 的 prompt 批量直接抛错、并把 KL 归因为 V。**任何 A/B 前先 `env | grep HERD` 自检并 `unset`**。

### Sage A1.5 启动参数调优（2026-11-28，13 个组合实测）

结论：**现有生产参数已是最优**，无参数改动能在不损质量下提速。逐项证据（`driver.py` 三路测量的完整口径）：

- `--lookup 0`（关 copy drafter）：单流 **−6.8%**、双并发 −3.6% ⇒ 默认 `--lookup 3` 必须保留（`--no-draft` 在本构建不关 lookup 路径，实测与 baseline 相同）。
- `--threads 4`：+0.01%（噪声）——10240/10240 专家全驻留时 CPU 路径不参与。
- `--batch 1`：单流无收益，prefill **−11.7%**，只省 71 MiB ⇒ 保持 `--batch 2`。
- `--window 4`、`--conversation-cache-mib auto`：噪声内；后者零 GPU 代价，仅对**跳会话/重启**前缀复用有意义（单会话内 `reused=2499` 本就生效，TTFT 2406 vs 2415 ms 无差）。
- `--prompt-batch 2048`：14540-token prefill **+4.4%**（1575.7→1647.5 tok/s），代价是 `vram_free_mib` 958→604 MiB；专家槽仍 10240/10240 ⇒ 仅当确认 262k 满载有余量时才开。
- `--kv q4_0`：`turboquant-kv` 与之硬互斥（`ERR turboquant-kv requires --kv q8_0`，fail-closed）；`none` 下可跑但双并发 72.27 < `turbo3v` 的 75.08。
- 死开关（HIP/gfx1030 上永不生效，勿再试）：`STRATA_FATTN` / `STRATA_FDEC`（`fattn.cu` 全文件在 `#if !defined(GGML_USE_HIP)` 内，HIP 侧 `fattn_fits()/fdec_fits()` 恒 `false`）、`STRATA_GDN_MMA`（`#ifdef STRATA_POLY_GDN_MMA`，HIP 未定义 ⇒ `needs a CUDA build`）、`--lock-experts`（`ulimit -l` = 8192 KiB）。
- `--window 12` 启动即退出（原因未查）；改动不应触碰 window 语义。

> **历史口径注记（2026-12-16 考古补正）**：下方「最终裁决（2026-11-28）」中的 DFlash-2 否定结论仅针对 **2026-11-28 Sage-A1P5（RX6800）旧 `features/dflash2/`**（该目录已删除）。关于 **2026-12 2×MTT S80 Qwen4 自研 `MusaFastDflash2` 及「DFlash-2 把 2 流转化成伪多流」路线的完整考古裁决与最新实测**，见文末 **[§7.16](#716-dflash-2把-2-流转化成伪多流全史考古裁决与-2-流现状2026-12-16)**；Wave X2–X38 全史账本见 **§7.13–§7.15**。

### 最终裁决（v2 优化战役，2026-11-28）

| 模块 | 二进制 md5（构建树） | 裁决 |
|---|---|---|
| `turboquant-kv`（D12 融合 decode kernel） | `b7dcae63311b1f399b8f3941c347f417`（历史 Turbo 构建） | **打赢裸跑**：65k decode 1.24–1.38×、65k prefill 1.22×、512 单流 1.027×（两种顺序一致，first8 逐位相同，`ctest -R turbo3` 3/3）；双并发 512 为 0.964–1.001（跟随专家槽噪声）。 |
| `dflash2`（Q4_K_M 草稿） | `9b0eac15851c4cb0562c21cbeb8edc14`（`build-dflash2`） | **结构上打不赢 `none`**：128/512 token、重复与非重复 prompt、rows 3/4、EVERY 1/3，一律 0.877–0.92×。 |
| 叠加 `turboquant-kv + dflash2` | `1de183ff`（两模块同二进制） | **不是净收益**：turbo 在 512 只值 +2.7%，dflash 付 −8%，叠加约 −6%。 |

### 一句话结论与最优部署参数（2026-11-28）

**生产最优 = `turboquant-kv` 单开（不叠加 dflash2）。** 最优部署参数：

```
HERD_MODULES=turboquant-kv
--max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0
```

理由一行版：turboquant 绝对吞吐 78–79.5 tok/s 与语域无关、长上下文 decode 1.24–1.38× / prefill 1.22×；`none` 只在高重复短文本靠 copy drafter 的运气偶尔领先（中文编码最多 +6.6%），长上下文大输；dflash2 任何语域净负、叠加更差。注意：3-bit V 非逐位无损（输出从第 1 token 可与 none 分叉，但 KL/top1 验收通过、统计无退化）；逐位可复现性场景用 `none`。262k 满载尚未用 D12 二进制复测（旧超时记录来自已废弃的标量二进制）。

- **turboquant 的赢面在长上下文**：D12 把 decode 从旧 split 路径的 0.9328 提到 1.24–1.38×，prefill 保持 1.22×；短序列 512 也有 1.027× 的真实领先。
- **dflash2 的败因不是可调参数**：草稿 6 层全是 `causal=false`、`window=2048`，每个 query 必须看全部已提交 key，`layers` 对 ctx 严格线性（斜率 **0.0215 ms/行**，ctx=508 时 `forward=17 ms` 与 `ROWS` 无关）；再加每轮约 7 ms 固定 launch 税。而 `none` 自带的 copy drafter 在 Sage 上命中 **51–72%** 且零草稿成本；DFlash2 草稿命中虽达 64%（q1=0.571），仍被每轮固定成本吃掉。
- 两者**不可叠加成净收益**，责任 100% 在 dflash2 一侧。

### 历史验证状态（2026-11-28）
- `build/upstream/strata-poly`：`22,077,312` B，已编好且链接 `herd::core`（ELF `[12] herd_modules`、`[13] herd_seams` 均为 anchor-only）。
- `ctest --test-dir build -R herd`：**4/4 PASS**（`herd.module_loader`、`herd.seams`、`herd.registry`、`herd.orphan_seam`）。
- `tools/verify_modules.py`：**18/18 PASS**。
- `git -C third_party/upstream status --porcelain`：**0 行改动**。
- **Git 提交状态**：`main` 已有多轮提交（v2 战役：`24b42e8`/`d65f498` 记录四方 A/B 与 turboquant D12；`de04e93`/`e0f8e6c`/`84f7322` 记录 dflash2 的窗口门控、reserve 修复与 512-token 裁决）。提交身份用 `git -c user.name='PolyStrataHerd' -c user.email='herd@localhost'`（全局未配置）。
- **2026-11-28 服务记录**：当时服务已停止，配置为 `--max-context 262144`；当前服务配置见下方「当前生产配置」。引擎日志 `/tmp/sage-poly-engine.log`，服务端日志 `/tmp/sage-serve.log`。

### RX 6800 官方零补丁实测基线（OpenAI SSE `/v1/chat/completions`，`temperature=0`，完整 511 间隔）

| 引擎与配置（`--kv q8_0 --vram-reserve-mib 1024`） | 显存常驻专家 | 场景 | 解码速率 (tok/s) | 端到端有效速率 (tok/s) | 间隔均值 / p50 / p95 (ms) |
| --- | --- | --- | ---: | ---: | --- |
| 对照：`atomic-engine-herd` `llama-server` (`-np 1 -c 65536`) | 全层 GPU | 单请求稳态 | 63.45 | — | 15.76 / — / — |
| `PolyStrataHerd` `--batch 1 --max-context 65536` | 10240 / 10240 (100%) | 单请求 512 tok | **84.12** | 59.01 | 11.89 / 12.83 / 17.89 |
| `PolyStrataHerd` `--batch 2 --max-context 65536` | 10179 / 10240 (99.4%) | 单请求 512 tok | 70.62 | 61.32 | 14.16 / 13.11 / 18.36 |
| `PolyStrataHerd` `--batch 2 --max-context 65536` | 10179 / 10240 (99.4%) | 双并发各 512 tok | **91.34**（37.18 + 54.16） | 62.46（wall 16.40s） | 双流 p50 14.83–14.84 ms |
| `PolyStrataHerd` `--batch 2 --max-context 32768` | 10179 / 10240 (99.4%) | 单请求 512 tok | 69.77 | 60.16 | 14.33 / 13.21 / 18.10 |
| `PolyStrataHerd` `--batch 2 --max-context 32768` | 10179 / 10240 (99.4%) | 双并发各 512 tok | **89.44**（36.09 + 53.35） | 61.04（wall 16.78s） | 双流 p50 14.81–14.83 ms |

---

### TurboQuant（Turbo3 V + Q8_0 K）实测基线

真实 prompt（22 token B-tree 问题）512 token 输出，`--max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 1024`，RX 6800：

| HERD_MODULES | decode tok/s | e2e tok/s | 间隔 mean / p50 / p95 (ms) | VRAM 峰值 |
|---|---:|---:|---|---:|
| `none` | 74.59（74.55 / 74.69 / 74.54） | 27.82 | 13.41 / 13.77 / 18.41 | 15378 MiB，10177 专家槽 |
| `turboquant-kv` | 69.62（69.75 / 69.56 / 69.56） | 27.02 | 14.37 / 14.90 / 18.87 | 15378 MiB，10186 专家槽 |

- 交错 3 轮（`none, tq, none, tq, none, tq`）配对，组内极差 0.15 / 0.19 tok/s；逐轮 tq/none 比值 0.9356 / 0.9313 / 0.9332，**不跨 1.0**，真实开销 **-6.4% ~ -6.9%**（均值 -6.65%）。早期单次配对的 -3.5% 由组间 3.5 tok/s 漂移造成，已作废。
- 前 8 个输出 token 两组逐位一致。
- 512 token 下两组 VRAM 峰值相同：`vram_elastic=1` 把省下的 KV 换成了专家槽（10177 → 10186）。满 262144 的 0.85 GiB 收益为公式算术，未实测。明细见 `features/turboquant-kv/MEASUREMENTS.md`。
- **长上下文代价**（7221 token prompt，同参数）：TTFT 4.82 → 13.44 s（prefill 1498 → 537 tok/s，慢 2.79 倍），输出前 32 个 token 两组完全一致。32-token 的 decode 采样不可靠（同一 `none` 配置两次测得 92.68 与 68.16，差 26%），不作比较；可靠指标只有 TTFT/prefill。满 262144 仍未测。
- **双并发代价**（`--batch 2`，两条 × 512 token）：合计 76.66 → 59.86 tok/s（**-21.9%**），每流 39.55 → 30.68 tok/s；两流 TTFT 均 0.43–0.45 s。双流下 attention 同时服务两个 sequence，Turbo3 解码量翻倍，开销远大于单流的 -6.65%。每流数字按到达顺序近似归属，合计与 wall 精确。瓦片版复测（10:22 二进制）：合计 74.76 → 61.84 tok/s（-17.3%），每流 38.5 → 31.7 tok/s，双并发开销收窄 4.6 个百分点，但单流退步 2.1%，净收益不成立。
- **长 prefill 的真因已定位；瓦片化实测无收益**：把 `attention_chunk_kernel` 的每 key 一次块级 barrier 改成 4-key 瓦片（32-lane shuffle 归约，acc 保持逐 key 原浮点顺序）后，7221-token TTFT 13.44 → 13.40 s（噪声内），说明 barrier 不是瓶颈。该瓦片化在 10:22 重新落地并编译（`attention.hip:323` `key_base += 4`、`:184` `split_target = 512`）：复测 7221-token TTFT 13.96 s（无收益），512 单流 68.15 / 68.14 vs `none` 74.61 / 72.79（比瓦片前的 69.6 退步约 2.1%），前 8 与 32 个 token 均与 `none` 逐位一致。结论：**无收益，已回滚**——`attention.hip` 恢复原 key 循环与 `split_target = 256`，`strata-poly` md5 `5395055cc865bf30b34f0e7f1127ddd9` 与重构前逐位相同；负结果与数字保留在 `MEASUREMENTS.md`。路径事实：`kv_ring()` 为假时长 prefill 走 `attend()`，其 `resident_fused_split` 承担全部 attention；`attention_chunk_kernel` 不在热点里，改它的 barrier 注定无效。决定性对照（同一 binary、只换 V 行格式）：`none` TTFT 4.82 s / 96.96 tok/s；`turboquant-kv` + Q8 V（`HERD_TURBOQUANT_DIAG_Q8=1`）11.46 s / 83.11；Turbo3 V 13.40 s / 79.04。**unpack 只占额外开销 1.94 s（23%）**；同一 Q8 行格式下仍比上游原生 attention 慢 2.38×，但 profiler 显示差额不在 `attention_chunk_kernel`（长 prefill 不执行它），而在 `resident_fused_split` 的 dispatch 粒度。`rocprofv3` 已定案（2000-token prompt，GPU 总 1.702 s / 16709 dispatch）：`resident_fused_split` **47.5%**（n=5030）、`resident_fused_merge` 1.4%（n=5030）、上游 MoE `i8m_*` 合计约 34%、`gdn_state_reg` 6.5%；`attention_chunk_kernel` **不在前 14**——长 prefill 根本不走它，所以改它的 barrier 注定无效。5030 ≈ 2000 token / `chunk_`(4) × 10 层：每次 `attend` 只摊 4 个 token，固定开销无法摊销。**唯一杠杆是提高 `chunk_`**，但它被 `score_ = chunk_ × n_head × max_context × 4 B` 约束（上游 `kScoreFloats = 16 Mi` floats）；`chunk_` 4→8 需 67→134 MB，当前 VRAM 余量约 991 MiB，可行，但必须先确认 morph 的 `alloc_caches` 是否分配 `score_`（它替换了上游 `qwen35.cpp:280-285`）。
- **成本模型**（推导见 `MEASUREMENTS.md`）：Turbo3 与 Q8 的 V 解码次数同阶（均为 `heads·n·dim`，理论下界 `kv_heads·n·dim`，两者同超 `heads/kv_heads` 倍），差异只在单元素成本（ALU 1.5–1.7× / 字节 0.39×）；长上下文 decode 的 32-token 采样不可比，只有 TTFT 可比。
- **测量禁忌**：prompt 不能用任意 token id。`100,200,300,400` 使模型退化、路由塌缩，测出 179 vs 119 tok/s 的虚高（差 2.5 倍）。必须用 tokenizer 编码真实文本。

### kv_head 归并（2026-11-27）

`features/turboquant-kv/src/attention.hip` 的 `resident_fused_split` 改为一个 block 服务同一 kv_head 的全部 query head（grid `dim3(splits, kv_heads, count)`），每 key 的 V 行解码一次到 `__shared__ float v_rows[8][256]`（8 KiB）再广播；V 解码次数 `n_cell × heads × 256` → `n_cell × kv_heads × 256`（16/2 时 8×）。K 仍按 head 重复解码。

- 7221-token prefill，交错 3 轮：none 4791/4804/4813 ms，tq 12076/12075/12113 ms，比值 2.514–2.521（改前 13440 ms / 2.79×）⇒ **-10.1% 耗时 / +11.3% tok/s**；8 token 逐位一致。
- 512-token 单流 decode，交错 3 轮：none 75.28 / tq 61.16 tok/s（比值 0.797–0.831，**-18.8%**），前 8 token 逐位一致；与历史 -6.65% 的 12 点差额**归因未定**（新 kernel 只影响 `key_launch ≥ 512` 的最后 23 步，不足以解释）。
- **归因（2026-11-27）**：归并让 prefill 变快、decode 变慢。prefill 的 grid 第三维 `count = chunk`（4 token）提供并行度；decode 时 `count = 1`，grid 只剩 4–6 个 block（旧 kernel 32–48）。**生产形态（decode 为主）用新 kernel 是净损失**。**已分流（2026-11-27）**：`attend()` 只在 `tokens >= 2` 时用归并 kernel（`attention.hip:448`），逐 token decode 回三 kernel 路径；双并发 512 合计 70.63/75.97 = **0.930**（回归版 0.731、改前 0.781），7221-token prefill TTFT 12.05/4.83 = 2.495× 保持；单流 tq 自报 152.9 tok/s **不是 kernel 速率**：那 512 token 退化成 period-55 完全周期序列（uniq 47 vs none 136、最长匹配 457 步），上游 copy 预测（`main.cpp:567,583`）因此接受 408/414 草稿。属 Turbo3 V 的 3-bit 量化质量缺陷（分叉在第 23 token、`key_launch < 512`，与分流/K 归并无关），已列为独立待办；`resident_values` 与 `attention_chunk_kernel` 仍未归并。

### Turbo3 V 长序列退化（2026-11-27，已定位）

- 三配置 512 token（22-token 真实 prompt、`temperature=0`、`--batch 2`）：`none` 不同 token 136 / 最长周期匹配 29；`turboquant-kv`（Turbo3 V）不同 token 47 / **period-55 匹配率 1.000 / 最长 457**，第 23 token 起与 `none` 分叉；`HERD_TURBOQUANT_DIAG_Q8=1`（Q8 V）不同 token 215 / 最长 22，第 88 token 才分叉。
- Teacher-forced 9 样本 logits：Turbo3 V vs `none` mean KL **0.00591**、max 0.02644、top-1 **8/9**（0.95 阈值不过）；Q8 V vs `none` **KL 0、top-1 9/9 逐位相同**。
- 结论：**Turbo3 V 是唯一误差源**，K（Q8_0）与 kernel 路径零贡献；单步误差小但贪心级联成周期退化。`scripts/serve-sage-a1p5.sh` 默认 `HERD_MODULES` 已改为 `none`；省约 0.85 GiB KV 需显式 `HERD_MODULES=turboquant-kv` 并接受质量风险。明细见 `features/turboquant-kv/MEASUREMENTS.md`。

### 3-bit prefill PMC 归因与寄存器阻塞修复（2026-11-27）

- PMC（rocprofv3，2000-token、\`--max-context 32768\`、650 dispatch）：VALU per wave-cycle **0.018**、SALU/VALU **0.581**、LDS/VALU 0.150、VMEM/VALU ≈0；VGPR 48 / LDS 9,216 B ⇒ 不是 occupancy、不是 LDS 带宽、不是 global 带宽，是**依赖停顿 + SALU 过重**。
- 修复：score 段把每批 key 的 8 个 K 值与 8 个 scales 读进 \`kreg[8]/sreg[8]\`，8 个 head 复用；乘加顺序与 shfl 树不变 ⇒ 逐位等价。LDS 读与 \`__half2float\` 各降 8×。
- 实测：2000-token（32768 档）3145 → **1670 ms** vs none 1449（2.170× → **1.152×**）；7221-token（262144 档）12076 → **9278 ms** vs none 4714（2.495× → **1.968×**）。两档 8 token 均逐位一致；ctest 2/2；md5 \`30e49ed0\`。
- ~~剩余：262144 档未达 1.5×，差额来自 \`score_\` 64 MiB 的缓存行为；下一步 \`chunk_\` 4→8/16。~~ **已更正并修复（2026-11-27）**：真正变量是 \`chunk_\` 随 \`max_context\` 反比缩小（\`seams.cpp:84\` 的 \`16<<20\` 预算：32768→32、262144→4；同一 2000-token prompt 的 dispatch 数 650 vs 5030）。预算提到 \`128<<20\` floats（\`score_\` 512 MiB）后 262144 下 \`chunk_\`=32：7221-token prefill **1.968× → 1.521×**（9278 → 7181 ms；none 4721 ms），32768 档 1.152× → 1.124×，8 token 逐位一致，\`ctest\` 2/2，md5 \`0b8b23ab\`。判据 ≤1.5× 差 0.02；\`score_\` 512 MiB 对专家槽的代价见 MEASUREMENTS「chunk_ 预算的代价与满载验收」。

### 3-bit prefill 慢 2.5× 的归因（2026-11-27，双配置 kernel 账本）

- 参数：7221-token 真实 prompt、`GEN 8`、`--max-context 32768 --batch 2 --kv q8_0 --vram-reserve-mib 1024`、`rocprofv3 --kernel-trace --stats`；两配置同二进制（3-bit，md5 `58cf5f2e`）、8 token 全同。
- GPU 总：`none` 3.830 s / 22,960 dispatch；`turboquant-kv` 8.100 s / 24,066。
- attention：`none` = `attn_softmax_block_kernel` 51.8 ms + `Cijk_Alik_Bljk_HSS` 510.9 ms + `Cijk_Ailk_Bljk_HSS` 264.6 ms = **827.3 ms**；`turboquant-kv` = `resident_fused_split` 5,026.4 ms + `resident_fused_merge` 83.5 ms = **5,109.9 ms**。
- 非 attention 的其余 kernel 逐一对应、差 <1%（如 `i8m_kernel<8,8>` 924.9 vs 930.1 ms，n 均为 2170）。GPU 总差 4.270 s vs attention 差 4.283 s ⇒ **100% 的额外时间在 attention**；dispatch 固定开销只占 ~3 ms。
- 每 MAC：`none` 3.1 ps vs 3-bit 19.1 ps（**6.18×**）。机制：`none` 的 prefill 读 prepared fp16 K 并走 Tensile GEMM；3-bit 在同一内循环里做标量解包（int8→float、3-bit 索引→查表→符号→norm）再 FMA。
- \`max_context\` 耦合：32768 时 prefill 1.816×，262144 时 2.495–2.521×。当时归因为 \`score_\` 缓冲 8 vs 64 MiB 的缓存行为，**该归因已被证伪**（见上一条修复）。做优化必须同时验证这两个档。
- 优化候选（未实施）：(1) prefill 前把 V/K 预解包成 fp16 临时缓冲（每层 7221 token 7.4 MiB、262144 时 2.68 GiB 按层复用），attention 只读 fp16，理论可把 5.11 s 拉回接近 0.83 s；(2) `chunk_` 4→8/16（dispatch 与 shared 复用，受 `score_` 64→128 MiB 约束）；(3) 旧 per-head kernel 对照；(4) K/V 解包分 warp。
- 明细与两份账本见 `features/turboquant-kv/MEASUREMENTS.md`「3-bit prefill 归因」。

### V 位宽 3→4 bit（2026-11-27，Turbo3 质量修复；已按用户方向回退至 3-bit）

- `Block` 50 → **66 B/128 dim**（2 B fp16 norm + 64 B 4-bit 索引），256-dim 头 100 → 132 B，K 仍 Q8_0。16 级 Lloyd-Max 码本（SQNR 20.18 dB，比 3-bit 的 14.62 dB 高 5.57 dB）；WHT/符号表/attention 乘加顺序未改。
- Teacher-forced 9 样本：mean KL 0.00426（3-bit 0.00591）、max 0.01234（0.02644）、top-1 **9/9**（8/9）⇒ PASS。
- 512-token 贪心：uniq 155、最优周期 9、匹配率 **0.060**、最长连续 8（3-bit 为 1.000 / 457）⇒ **period-55 完全周期退化已消除**；仍与 `none` 第 4 token 分叉（单步误差，不再级联）。
- 性能：7221-token prefill 2.492×（3-bit 2.495×，+32% V 解码量在 prefill 无额外代价）、单流 512 decode 0.927、**双并发合计 0.806–0.811（2 轮；3-bit 为 0.930）**——132 B/头 V 行在双流带宽压力下代价更大，这是质量的直接价格。`ctest -R turbo3` 2/2 PASS；md5 `cd727c85ce5183702efd8e03efc0d60d`。
- `scripts/serve-sage-a1p5.sh` 默认仍为 `none`：4-bit 修复了质量，但双并发 decode 代价 -19%，切换生产默认值需要明确接受该代价并补满 262144 实测。

### 满载 262144 验收（2026-11-27）

- 上下文上限：prompt 长度 = `--max-context` 会被拒（`ERR prompt (262144 tokens) + max_new (8) exceeds the context`），可用上限 **262136**。
- `none`（默认）/262,136-token 真实 prompt/GEN 8：**exit 0**，prefill **1,204,601 ms = 217.6 tok/s**，decode 8 token 663 ms，输出 `198,262,46369,1102,74451,25,198,262`，**10179/10240 专家**，末余 980 MiB，整进程 wall 1224.8 s。吞吐随长度衰减：82k→558 tok/s、210k→265、262k→218。
- `turboquant-kv`（3-bit、`score_` 512 MiB）：**exit 124**（1750 s 上限），prefill 到 **156,467/262,136（59.7%）**、90.2 tok/s、9798/10240 专家、无 OOM。⇒ **7k 时的 1.521× 不能外推到长上下文**：turboquant 在 102,400 token 时实测 137.5 tok/s，而 `none` 在 81,920 时 558.4、209,715 时 264.7（不同进度点，非同点对照；插值未实测），10 万量级的差距约 3–4×。262k 满载只能用 `none`。
- 未测：turboquant 完整满载 TTFT、32k/64k 档的比值曲线（划定适用区间所需）。

### TurboQuant 3-bit 净收益（2026-11-27，结论：本部署不值得）

- 名义 V 节省 860.0 MiB @262144（344 B/token/layer × 10 层 × 262144），但 `score_` 64→512 MiB 让加载时多占 448 MiB；KV 池懒分配 ⇒ 加载时无 KV 可省，专家槽 10179 → **9798**（−381，每槽 1.067 MiB，加载 VRAM 仅 +41.6 MiB）。
- 代价：prefill 7,221 token 1.521×、262k 满载不可用（1750 s 到 59.7%）、双并发 512 两轮 0.824 / 0.893（α_l2 轮 0.942；none 稳定在 74.9–75.6，波动全在 turboquant ⇒ decode −6%~−18%）。
- 只在两种条件下值得：`none` 在 max_context 会 OOM（本机 262136 后仍余 980 MiB，未发生）；或 `score_` 回 64 Mi（净省 860 MiB，prefill 回 1.97×）。

### 当前生产配置

`configs/strata-sage-a1p5.json` 使用 `build/wip-sage/upstream/strata-poly` 和 `--max-context 524288 --batch 2 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`。这是配置上限，非满载验收。`scripts/serve-sage-a1p5.sh` 默认 `HERD_MODULES=turboquant-kv` 且 `HERD_TQ_KV=turbo4k3v`；可选 `turbo3v`、`saw4k4v` 或关闭布局，未知值 fail-closed。

## 5. 下一阶段优化切入点（v2+，均须不改上游）

> 2026-11-28 更新：v2 战役的 turboquant / dflash2 结论见 §4「最终裁决」。本节只列**仍未回答**的事项。

### 已答复（不要再当新任务）

1. **`--batch 2` 的 61 专家溢出已解**：`--vram-reserve-mib 512 --expert-gpu-reserve-mib 0` 让 10240/10240 专家全驻留；这同时是 dflash2 armed 能工作的前提（缺 `--expert-gpu-reserve-mib 0` 会少 46 槽，并让每轮多付 ~15 ms 专家重载——这正是历史「捕获簿记 15.5 ms」误诊的根源）。
2. **gfx1030 的 GPU kernel 账本已拆**：`rocprofv3` 证明长 prefill 热点在 `resident_fused_split`（47.5%），`attention_chunk_kernel` 不在热点里；优化因此落在 D12 融合 kernel 而非 barrier 微调。
3. **专家全驻留后单流回到 ~84 tok/s 量级**（此前误归因于硬件上限）。

### 仍开放（按价值）

1. **turboquant 长上下文双并发（65k/131k）与 262136 满载复测**：D12 融合 kernel 只在单流 65k 与 512 上验收；262k 满载旧记录（59.7% 超时）来自标量旧二进制，不可外推，需用 `b7dcae63` 重测。双并发 65k/131k 仍走 `ov_split_seqs`（~0.93 量级），融合路径未覆盖。
2. **双并发 TTFT 串行毛刺（2.5s / 7.0s）**：稳态 p50 仅 14.8 ms/流，但端到端被长 TTFT 拉低至 62.46 tok/s；`engine/src/poly/main.cpp` 的 `BGEN`/`BCO` 调度与图捕获是入口，再决定是配置/协议驱动还是 L2 seam。
3. **dflash2 的 token ~270 精度分叉（仅出现在高度重复输出上）未裁决**：证据指向「`none` 自身输出已成周期序列、相位一移就全不同」而非 dflash2 状态损坏；判据未做（同配置重跑看分叉位置是否固定 + `ROWS=2` 是否仍在 270 分叉）。
4. **dflash2 唯一理论翻盘杠杆（仓库外）**：把草稿命中 q 从 0.64 提到 0.8+（草稿模型与 Sage 的对齐），需外部训练；仓库内调度已到地板（固定 ~7 ms launch + 0.0215 ms/行）。
5. **任何新功能模块接入流程**：
   - 新建 `features/<name>/CMakeLists.txt` 调用 `herd_declare_feature(...)`，并在 `features/CMakeLists.txt` 按依赖顺序注册；
   - 同步更新 `tools/verify_modules.py` 的选择器断言（从空集扩展为覆盖新模块）；
   - 交付必须附带：关闭模块时的官方零补丁对照（报告是否逐位一致；如不一致，按第 1 节的数值规则核查）、开启模块时的数值验收（KL + top-1），以及 512 tok × 511 间隔的 A/B 实测。

### DFlash2 草稿（Q4_K_M）现状（最终裁决，2026-11-28）

> **结论：在 Sage-A1P5 上结构上打不赢 `none`（0.877–0.92×，跨 128/512 token、重复与非重复 prompt、rows 3/4、EVERY 1/3）。** 历史 `1.114×/1.108×` 已作废——那几轮 DFlash2 因 46 专家槽缺口被 `arm_rows` 永久 `disable`，从未真正草稿。下方旧段保留作历史，以本段裁决为准。

草稿模型 `/home/kunweiz/models/dflash2-qwen36-35b-a3b/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf`（architecture=dflash，6 层，file_type 15），词表与 Sage 的 248320 条逐字节相同，loader 14 项几何断言全过。

- 接线：`features/dflash2` 已挂载到 `strata-poly`；`HERD_MODULES=dflash2` 安装 7 条 seam；仅当 `HERD_DFLASH2_CHECKPOINT` 非空才 armed，armed 要求 `--batch 0 --no-graphs`，未 armed 时零行为改变。补丁点：`Engine::eval`、`Engine::window`、`Engine::keep`、`Engine::read`、`Qwen35::layer_tail`、`SuffixDrafter::propose/reset`；捕获环按绝对 position 打标签，容量 2048 行 × 8 层 × 2048 float。
- 正确性：真实 Sage + 真实草稿、32 token、`temperature=0` 语义，开启/关闭输出 `cmp` 字节一致；接受率 proposed=27 accepted=18 = 66.7%。
- 速度：同一提示 32 token，关闭 77.42–77.48 tok/s，开启 46.69 tok/s（早期版本 19.38）。草稿 33.8 ms/轮（forward 16.0、logits 6.1、projection 5.5、sort 5.1），每轮 2.46 token，盈亏平衡需 ≤18.8 ms/轮，当前仍慢约 1.8 倍。**尚不可作为生产加速启用。**
- 负结果：GPU selector 因每候选同步比 CPU 慢（29.66 vs 41.81 tok/s），需显式 `HERD_DFLASH2_SELECTOR=gpu` 才启用；workspace 复用对短样本无改善。
- **2026-11-27 PROFILE 实测**（`features/dflash2/VERIFICATION.md`）：短 ctx（22→52）每轮 `context` 0.89–1.38 ms、`output_copy` 0.08–0.19 ms、`layers` 15.6–22.3 ms ⇒ **草稿 KV 增量缓存不做**（ctx 侧仅占 forward 5–8%）；2047 前缀 `context` 58.2 ms，但 `layers` 535 ms（87%），缓存救不了长前缀。固定项 `logits` 6.1 + `selector_other` 10.9 ms 才是下一步。

- **已交付的净收益（即使打不赢）**：`arm_rows` 的 `retryable` 修复（专家未全上卡时只跳过本轮、不再永久 disable——这是所有历史测量作废的根因）；`CommittedRows::adopt()` 一次性 `reserve(capacity_)`（512 token 下 `commit` 33.6 → 0.38 ms/轮）；`kSafeWindow=4` 消除 `FORCE_T=5` 状态分叉；`HERD_DFLASH2_EVERY=N` 稀疏投机（512 最优 N=3）；生产配置 `--vram-reserve-mib 512 --expert-gpu-reserve-mib 0 HERD_DFLASH2_WARMUP_ROUNDS=0`（10240/10240 专家、零 arm skip、accept 0.62）。
- 接线已扩为 8 条 seam（新增 `dflash2.choose`，修 `DraftPolicy::choose` 的限窗缺陷）。
- 未完成：token ~270 精度分叉裁决（见 §5）、`--batch 2` 双并发。详见 `features/dflash2/VERIFICATION.md` 第八/九轮。

---

## 6. 优化思潮与黑话 Open-Closed 总表（2026-12-12 实时更新，2× MTT S80 / Qwen4）

> **准入铁律（零 `sorry` 第一性原理原则）**：
> 1. **任何思潮/方法进入 `CLOSED-FALSIFIED`，必须给出显式、无 `sorry`、可追溯至第一性原理的严格数学证明**（公理/硬件规范 → 显式推导 → 结论 → 严格适用边界）。
> 2. **严禁以“随便试了一个版本跑慢了/报错了”就对整条路线判死刑**。凡未穷尽变通法与变种、或仅在某个受限配置下跑负的条目，**一律不得进入 `CLOSED-FALSIFIED`**，必须留在 **`OPEN` 表**（标记 `[已有失败特例·变种待探]`），如实记录已失败特例及其败因，并显式列出未证伪的变通方向。
> 3. **当前代码基线**：`HEAD` (`06069a6`，父基线 `c3cfb6e`) + Wave N 收紧 + 分段 O‑05、GU 分条与 U3 逐页读取（远端 `2× MTT S80 (mp_21)` `kunweiz@172.24.14.181`，`Qwen4-35B-A3B-UD-IQ2_M-merged.gguf`，本轮测试切层 **`--layer-split 22`**，`HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft`，`HERD_LEAP=1`，`HERD_TQ_KV=saw4k4v --kv q8_0`，`--max-context 4096 --batch 8 --lookup 0 --batch-mtp`）。
> 4. **历史 128-token 工程对照（非 512-token 性能验收）（Wave M10-V，0 额外 env，`build/musa-mp21/upstream/strata-poly` md5 `5392927043add99d008472acc496c61b`，`decode.cu.o` 全表 324/324 核 `.private_memory_size == 0` / 活跃 decode 核 `0 B LMEM` & `0 atomic`，双卡 `14196/16335 MiB` 0 泄漏，3 臂 60/60 槽对照 `R0_nodraft_sp22` 金标 100% BIT-EXACT；落盘远端 `~/.cache/herd_tmp_bak/wm10v_{elf_audit,final_default_ab}.json`）**：
>    - **单流（`B=1`）**：NoDraft `51.77–55.19 tok/s`；Pure MTP（2 轮冷启均值）`g1_nl` **`60.39`**（峰值 `60.49`, `+9.42%`）、`g1_doc288a` **`58.56`**（`+8.63%`）、`g1_doc288` **`59.00`**（峰值 `59.11`, `+6.95%`）、`g1_doc1024` **`55.58`**（峰值 `55.67`, `+7.36%`）；
>    - **双流优先目标（`B=2` Tik-Tok + MTP）**：`b2_288` NoDraft **`100.02`** → MTP **`115.68 tok/s`**（Run1 `115.64` / Run2 **`115.72`**，**`+15.66%`**，较 `c3cfb6e` `~90 tok/s` 提升 **`+28.5%`**）；`b2_1280` NoDraft `93.29` → MTP **`106.40 tok/s`**（Run1 `106.31` / Run2 **`106.48`**，**`+14.05%`**）；
>    - **更多流（`B=4 / B=8` Packed Tik-Tok + MTP）**：`b4_mix` NoDraft `133.14` → MTP **`134.03 tok/s`**（Run1 `134.06` / Run2 `133.99`，较 `c3cfb6e` `81.72` 提升 **`+64.0%`**）；`b8_mix` NoDraft `170.29` → MTP **`173.38 tok/s`**（Run1 `173.09` / Run2 **`173.68`**，较 `c3cfb6e` `88.89` 提升 **`+95.1%`**）。
>    - **2026-12-12 Wave N 收紧 + Wave O-1/O-2 编译产物（md5 `89e0eb910b08c3d442575657a139004d`，体积 `173→163 MiB`）**：已裁剪 11 项实证负/零收益实验，`decode.cu.o` 全表 **341/341 核 `priv==0`**；Wave O-1 `r1_argmax{,_range}` **`88→46 VGPR (-42, 4-Cluster)`**、Wave O-2 6 枚 GR R2 主力核 **`66/73→43..57 VGPR (-9..-18, 2/4-Cluster)`**、Direct U4/U8 30 枚核全部回正 `(+0 VGPR)`。后续集成证据见 §6.2，勿把旧镜像的资源数当成新镜像。
>    - **当前工作镜像（md5 `f1358931`）**：`decode.cu.o` 全部 **343 核 `priv==0`**（`sha256 d96a46f3…`）；**仍有 5 个核含全局原子**，不要写成全表零原子。Wave O-1/O-2 与上一条相同；四行 LM head 非 inline 现为 **56 VGPR（R2）/64 VGPR（R4）**，`56/64` 均已满足 64 目标。Wave O-3 的 `ov_saw_skinny_window2_hot` 实测仍 **97/101 VGPR**，`window_hot<Split>` **96 VGPR**，不能声称已压至 64；`ov_saw_skinny_seqs` **103/104 VGPR**，fused/hot 变种另有 1 原子。

**双 S80 实测（f1358931，sp22，默认，不额外开启量化）**：证据目录 \~/.cache/herd_tmp_bak/o20-aUBkkZ/。同版对照用 `--lookup 0`，对比分别指定 `--no-draft` 与 `--batch-mtp`。`operands{nd,mtp}.{json,timing.json}` 记录 288-token 输入、所有输出、每槽首尾与 511 个间隔；每臂单流 512 + 双流各 512，共 1536 个 token 全部相同，rc=0，两卡均恢复至 14196 MiB 空闲。客户端单流 55.00→63.11 tok/s，双流合计 93.40→109.79 tok/s（含第 2 槽入场等待）。MTP 单流 p95 间隔 46.82 ms，较 NoDraft 18.75 ms 更长。不要把此对照算成相对 M10‑V 的增幅。

`operands.json` 的历史口径 8 场景各 128 token：20/20，g1_nl 58.13，b2_288/1280 110.96/102.42，b4_mix 144.56，b8_mix 194.54 tok/s。BGEN 的这组吞吐自最后一条 BADM 起算；不是上段完整间隔。`operandsrot.json` 在换序压力下 31/32，详见 O-20，不能声称已解决换序一致性。

**同版 512-token 完整口径（`f1358931`，`g1_doc288` 与 `b2_288`，`temperature=0`，`--lookup 0`，完整 511 个间隔）**

| 场景 | MTP 单流 | NoDraft 单流 | MTP 双流合计 | NoDraft 双流合计 | token 一致 |
|---|---:|---:|---:|---:|---|
| `g1_doc288`，512 token | **63.11** | 55.00 | — | — | 512/512 |
| `b2_288`，每槽 512 token | — | — | **109.79** | 93.40 | 2×512/2×512 |

同版 NoDraft 到 MTP：单流 +14.7%，双流合计 +17.5%。相对历史 M10‑V（不同二进制）的 128-token 8 场景：本镜像 `g1_nl` 58.13、`b2_288` 110.96（-3.7%/-4.1%），`b4_mix`/`b8_mix` 144.56/194.54（+7.8%/+12.2%）；三类不能合并成一个“提速”结论。本镜像 MTP 的 p95 到达间隔为 46.82 ms，NoDraft 为 18.75 ms；增加 MTP 后 p95 更差，不能只报平均值。

**本轮收紧的代码改动（已在 `f1358931` 中）**：GU 分条/定长 GDN/GR R2 按消费位置分流的 ≤64 VGPR 路；U3 四行词表由每 16 lane 一次装入当前权重页并流式复用；IMMA 非供给 lane 与末轮预取槽显式初始化；冷段 DP4A 的 16-bit 查询先合并高低字节再归约。均为候选实现，除默认 20/20 外仍需按下面的独立资源/质量门槛验收。

### 6.1 `mp_21`（MTT S80）观测物理量与安全红线

- **硬件参数**：$N_{\text{MP}} = 32$、`L2 = 0`、GDDR6 实测峰值 $\text{BW}_{\text{GDDR}} \approx 407.75\text{ GB/s}$、2–3 MB 重读微基准的有效带宽（非 SLC 规格） $499.2\text{–}606\text{ GB/s}$、`clock64()` 固定 `~12.5 MHz` 墙钟、`ASYNC_ENGINE_COUNT = 2`。
- **关键微架构观测与编译器铁律（含 2026-12-12 实机血泪教训）**：
  - 空核 Graph 切核约 2.15 µs。重复读取同一 2 MiB 的 20 个节点，串行 253.75 µs、无边 69.59 µs。后者是按逻辑字节数折算的 602.8 GB/s，不是物理带宽，也不能据此辨认驱动插入了哪条 fence、哪级缓存失效。
  - 8 KiB 常量表的发散索引原型实测 104.8 GB/s，串行广播只是待验证原因；不排除访存布局、解码和占用率的影响。
  - 单行 U2 / U4 对照只测了一组实现，不构成指令吞吐上限，见 O-18。
  - **`MUSA_MEMCPY_PATH=3` (`CE`) 假快陷阱**：返回 **`rc=801 (NOT_SUPPORTED)`** 且不拷贝数据（未检 `rc` 时误测出 `3.41 µs`）；`MUSA_MEMCPY_PATH=1` 退化至 `708 ms`；生产必须保持 `MUSA_MEMCPY_PATH=0`；
  - **三级资源占用悬崖**：
    1. **3 KiB SMEM 4-Cluster 悬崖**：静态 SMEM + ~532 B 元数据必须 **`<= 3,072 B`**；`mp_21` 上 `__shfl_down_sync` 隐式分配 512 B SMEM，**一律改用 `__shfl_xor_sync`**；
    2. **VGPR 占用率悬崖**：256T 核存在 **48-VGPR（4-Cluster）** 与 **64-VGPR（2-Cluster）** 两道悬崖（`65 VGPR` 直接跌至 1-Cluster）；重核若 `__launch_bounds__(256, 4)` 触发 LMEM 溢出，降档为 `(256, 2)` 守住 `0 B` LMEM；
    3. **0 全局原子红线**：计算热核严禁 `atomicAdd`（哪怕在死分支中出现亦诱发 ~3.65× 性能退化）；实测同一 144-CTA 负载 1-atomic `82.80 µs` vs 0-atomic Per-CTA Flag `24.71 µs`（快 `3.35×`）；
  - **ELF `.note` 审计口径与 `mcc` 铁律**：
    1. 审计 LMEM 必须核查 ELF `.note` 字段 **`.private_memory_size`**（**不是** `.local_memory_size`），并同步核查 `.temp_reg_count`、`.shared_memory_size`、`.global_atomic_count`；
    2. `mp_21` 上 `__device__ __noinline__` 函数调用及 `float&` 传址逃逸会引入真实栈帧溢出（实证 `qsa_rope_sincos_noinline` 致 `priv=24`、VGPR `91..94`，改按值返回 `__forceinline__ float2` 后 `priv=0` 且 VGPR 反降为 `67..90`）；
    3. `mcc -O3` NoAlias 下**严禁把同一 `union` 的重叠成员传给 `__restrict__` 形参**（C99 §6.7.3.1 UB，曾致 `U3_main` `fw256_r128` 坍塌为全 `42140`）；
    4. `mtgpu` 寄存器约束用 `"+R"`，不用 `"+r"`。不要对包含条件屏障的循环计数器施加强制寄存器约束。R4 融合核故障与调整见 O-21；不能仅凭源码或 VGPR 数判定故障根因。
    5. **Direct IMMA 循环尾部寄存器合并铁律**：双缓冲循环（如 `imma_u4/u8_c64_direct_decode_kernel`）末尾必须保持无条件 `wc[s] = wn[s]; bc[nb] = bn[nb];`；改为 `if (kt + 1 < k)` / `if (act_a)` 条件写回会打断 LLVM PHI 合并，导致全系 30 实例 `+10..+48 VGPR` 暴涨； 保持无条件更新时仍须初始化无下一拍的预取槽，以及非供给 lane 的寄存器：IMMA 的硬件忽略某些输入，不代表 C++ 可以读取未初始化分量。这个缺陷与 B8 首差的因果关系尚未证明。
    6. **核参数走独立 Shared Regs**：`mp_21` 函数参数位于 `.shared_reg_count` 而非 VGPR（实证 `ov_saw_skinny_window` 少 4 指针仍 94 VGPR），压 VGPR 应优先砍 V-loop/Softmax/Epilogue 未控展开与跨段存活寄存器数组（如 `qr[4]` 16 VGPR）；
    7. **「CDM 分段 + 伪硬同步大核 + 跨矩阵预取」实验边界**（历史讨论 `01a2534d`，12 月 10 日）：让图依赖负责跨阶段发布，高并发核内用寄存器预取和分区归约，避免持槽等待。MemOps 失败不否决条件图，更不否决这种组合。
       - 空载树屏障在若干 32–256 CTA 配置未超时，257 超时；三阶段负载 256 已超时。占用率查询不是驻留契约。超时必须由整个 CTA 一致退出，不能只让 lane 0 在块屏障前返回。
       - 带父节点的等待探针中先加等待方曾超时，先加发信方读到 8 ticks。先发信再串行执行也会读到标志，不能据此宣称并驻或保证拓扑顺序。无依赖才可直接去边；有数据依赖须保证写完、发布、可见和进展。
       - 旧 `stitch_monster_probe` TEST 3 按 `s*64+b` 寻址，16 步需要 1024 行却只分配 256 行；`timeout=10005` 可能是标志越界覆写，整组作废。旧四路 fork-join 的输出区也部分重叠。只比首元素、全常量 XOR、未复查计时段错误均不是正确性证据。
       - Driver 5.2.0 的条件图可用性证据见 O-01。把不透明 handle 当设备地址是版本相关实验，不是公开 ABI，不能据此依赖它做生产控制。
  - 单层存在 10 段全向量数据依赖（`hc_attn_down → hc_attn_up → qkv → GDN/Attn → wo → hc_ffn_down → hc_ffn_up → Router → MoE_GU → MoE_DOWN`）；
  - 任何跨 CTA 等待必须带 `clock64()` 超时保护；退出销毁必须遵守 **Mystery 2 偏序**（`P2P 清理 → GraphExec 销毁 → 静态缓冲释放 → 置空 P2P-touched e->st_ → ~Engine()`）；带伤必走 `watchdog-hard-reboot`，严禁 `kill -9` 或软重启。

---

### 6.2 OPEN 表（仍开放条目：2026-12-12 实机 6 大项目裁决实时更新）

> **2026-12-14 增量**：本轮 Wave CDM-11→CDM-15 的全部新证据、新 OPEN 项（`CDM-12C` SDK 陷阱、`q4_qsa_topk` 0-atomic、`DRW2` 合并、`blk.40` 稀疏、U3 dedup 压 VGPR、`SuffixDrafter` 门控）与真机账本，集中在 **§7.11**；下表未逐条回填，避免与历史条目冲突。
> **2026-12-14 晚增量（Wave X1）**：新增 **`O-23`**（`mp_21` 三条硬件税：`__shfl_*`=集群互斥、`__ballot_*`=串行分支树、标准数学库=软件巨展开），证据与微基准见 **§7.12.1**；同时 **§7.11.8 第 2 条（`half2float` 软件循环）已证伪**，见 §7.11.8 更正框。

> 原 O-07、09、10、13、22 的已交付范围见 §6.3。以下记录针对具体配置；微基准不等同于正常引擎净收益。

| ID | 状态标签 | 黑话 / 思潮代号 | 原始思潮、已有实证/失败特例与尚未被证伪的变通法 / 变种 | 当前源码锚点 / 缺口 |
|---|---|---|---|---|
| **O-01** | `[原生三型+五臂闭环已验·物理边界量化]` | CDM 条件分支与循环 | `mp_21` 上测到 MemWaitWrite / MemAtomicValue / StreamMemOps 返回 801。条件节点是独立入口：使用当前 context 和 `muGraphAddNode`，历史 `wave_n_cdm_results.txt` 的 IF 两臂计数为 0/1，耗时 9.62/76.86 µs；WHILE 1/4/16/64 次计数相符，64 步共 4421.18 µs。此前 201 不是不支持的证据。 | 闭环尚须验证 KV、拒绝回退、EOS/取消、跨卡握手和 Host 开销，未测整图提速。  探针侧已本地升级逐区逐元素校验与 Graph 多依赖 join（sibling_reads/cross_node 均有独占区 join 消费），设备臂执行与条件图闭环（KV/拒绝/EOS/取消/跨卡握手）仍待远端执行验。 本波远端实测（md5 057ee57b，wave-remote2）：探针 o01 符号表 muGraphAddMemWaitWriteNode/MemAtomicNode/GraphAddNode/Instantiate/Launch 均 EXPORTED_DECLARED、muGraphAddConditionalNode NOT_EXPORTED、muGraphConditionalHandleCreate EXPORTED_NO_HEADER；首探针 muGraphAddMemAtomicNode rc=801 后整臂停（rc=77 设计口），IF/WHILE 条件臂全执行未在本轮跑完，该停点修复进行中。801 为通用哨兵，不构成条件节点不可用证据；下方闭环臂仍在探针内待远端逐臂执行，不改本条状态标签。  本波远端已对新探针全臂执行（o01 RC=0）：MemAtomic/MemWaitWrite 两节点仍回 801 哨兵记 SKIP，IF 两臂 branch=0x0/0xa1530de PASS，WHILE 以探针侧 1/4/16/64 遍顺序 IF 体驱动四档回读 PASS（非驱动原生 WHILE 节点，SDK 无此型）；条件图闭环五臂探针内仍无，缺口保持。 **Wave CDM-1 实机全闭环完结（2026-12-12，`tools/musa_cdm_closed_loop_probe.cpp` + `features/grouped-moe/src/musa_cdm_graph.hpp`）**：更正前误判——`<musa.h>` 明确定义了 `MU_GRAPH_COND_TYPE_IF=0`/`WHILE=1`/`SWITCH=2`，Driver 5.2.0 实机三型全通：① `IF_ELSE(size=2)` 0/1→`0x2222/0x1111` PASS、`SWITCH(size=3)` 0/1/2/3→`0xa0/a1/a2/0x0` PASS；② **闭环 5 臂全 PASS**：(1) **KV 推进**（单实例化原生 `WHILE` 16/16 步 `kv_pos=20`, `1510.18 µs`, 16×128 逐元素 exact）、(2) **投机接受/拒绝回退**（GPU verifier 写 handle 驱动原生 `IF_ELSE(size=2)`：accept `kv_pos=4/acc=1/rb=0`、reject `kv_pos=3/acc=0/rb=1` 快照还原逐元素 exact）、(3) **EOS/取消早停**（同 `WHILE` 图重放：EOS@step3 仅跑 `3/16` 步 `393.65 µs`，cancel@step2 仅跑 `2/16` 步 `382.37 µs`，余步硬件跳过零写入）、(4) **跨卡 P2P 握手（GPU0↔GPU1）**（GPU1 写普通 P2P 缓冲 `d_flag0` + GPU0 本地桥接核写 handle；严禁跨卡直写不透明 handle！`stop=0→3011.0`, `stop=1→0.0` 逐元素 PASS，干净拆 P2P）、(5) **Host 开销与物理拐点（K=16）**：`spin=0` 下 `host_sync=97.1–98.6 µs/step` > `native_while=77.9–83.5 µs/step`（胜 host_sync `14–21 µs/step`），但 `host_pipe=32.9 µs/step` 仍快于 `native_while` `45–51 µs/step`；`spin=200k`（~16ms/步实模尺度）下 `host_sync=16212.6`, `native_while=16172.3`, `host_pipe=16034.3 µs/step`。结论：单流/强同步路径原生 WHILE 净省 ~14–40 µs/step；双流 `bgen_mtp_tiktok` 已靠主机流水线达到 `32.9 µs/step`，不得用 WHILE 替代主机 ping-pong 流水。|
| **O-02** | `[已闭环·间接状态表+SetParams均验]` | GPU 推进图参数 | **Wave CDM-1 实机完结（2026-12-12）**：① 设备端推进：单实例化原生 `WHILE` 图内通过 `DeviceStepState*` 间接状态表驱动 16 步（`pos_table`/`scale_table`/`kv_pos`/`step++` 全设备端推进，0 次 Host `SetParams`），16×128 逐元素 exact PASS；② Host 端按值标量更新：`musaGraphExecKernelNodeSetParams` 实测 `rc=0`, `got1=111→got2=222`, 耗时 **`6.29–7.57 µs`** PASS；③ 实测 `MUSA_KERNEL_STRUCT_WRITABLE=1` 不改变 `SetParams` 行为亦无公开设备端按值参数改写 ABI，生产设备端推进统一采用 `DeviceStepState*` 间接表。 | `tools/musa_cdm_closed_loop_probe.cpp`, `features/grouped-moe/src/musa_cdm_graph.hpp` |
| **O-03** | `[2MB SLC层级证毕·真矩阵融合胜1.13×]` | 独立节点 fork-join | 重复读加速见 §6.1。早期模拟投影四路 35.23 / 34.15 µs 存在输出重叠，不能采信；16+128 两路 33.91 / 33.89 µs 未校验全输出。 | 需同一输入、独占输出、真实 join 消费及跨重放校验，和现有合核对比。  探针已本地改为逐区逐元素校验（host 公式独立参考）并补多依赖 join_sum 独占区消费；无边重复读的层级（SLC vs L1）与远端执行仍待验。 本波远端实测（o03 臂 rc=0，wave-remote2）：read_once 175.80µs、read_twice_one_kernel 217.48µs、sibling_reads 164.68µs/A_to_B 186.00µs（3 节点含真 join，逐元素校验过）、memory_chain 407.68µs(64 节点逐词校验过），且 o17 warm/cross_node 臂 rc=0（join 逐元素过）。逻辑 GB/s（11.9–25.5）为按逻辑字节折算非物理带宽，复读层级（SLC/L1）仍待验，不据吞吐冒充层级结论。 **Wave CDM-1 实机层级与真矩阵裁决（2026-12-12）**：① 工作集扫频（16KB→8192KB）：16KB–2048KB 内 `twice/once=1.00–1.05×`、`sib/once=1.01–1.02×`；**越过 2MB SLC 达 8192KB（GDDR6）时**，`twice` 跳至 `204.04 µs (1.23×)`、`A_to_B` 跳至 `211.20 µs`，而无边 `sibling_reads` 仍为 **`169.44 µs (1.02× of once，快 A_to_B 41.8 µs)`**——物理证毕：无边兄弟核并发执行在 2MB SLC 热窗内合并读，跨核串行超过 2MB 即逐出 SLC；② 真矩阵对照（Qwen4 尺度 `K=2048, N=512` Gate+Up+SiLU）：3 节点 `fork_join=194.32 µs` 慢于 1 节点 `fused=172.20 µs`（**融合胜 `1.13×`**），证毕共享小输入 `x` 的独立权重投影融合严格优于 Graph fork-join。 **Wave CDM-3 实机 Graph 分叉合并验毕（2026-12-12，`300bd7de`，`HERD_MUSA_U3_SPLIT_SH` opt-in 默认 `0`）**：拆出独立 U4 Shared 核 `imma_u4_shared_gu_only_r2_kernel`（`67 VGPR, 2580 B SMEM, priv=0`）与 `imma_u4_shared_down_only_r2_kernel`（**`42 VGPR, 1636 B SMEM, priv=0`**），使 `U3 DOWN <2/4/8,false>` 全压至 `64 VGPR`、`U3 GU <2,false>` 压至 `63 VGPR`，并验证 `=3`（仅 DOWN 拆）、`=1`（串行拆）、`=2`（真 O-03 无边 MUSA Graph 兄弟核 fork-join）与 `mega_2_bc` 四臂：全臂 `rc=0`、`p2p_after==p2p_before`、**`16/16` 对 `base` 逐 token exact**；`B2` 全线微升（`b2_288 110.47→110.62`, `b2_1280 114.92→115.33`），但 `B4/B8` 净亏 `-0.36..-0.87 tok/s`（`b4_mix 145.65→144.87/145.29`, `b8_mix 195.64→194.77/195.20`），因 `U3 GU <4/8,false>` 仍为 `76 VGPR` 未破 64 悬崖且每层新增 2 次发射/事件同步；保持 opt-in `0`。 |
| **O-04** | `[已有失败特例·变种待探]` | 无自旋末班车 / GDN Split-V | 脏、空 SLC 探针分别 1.20、1.13 µs。64/128 CTA 树屏障 19.35/36.64 µs，单广播实验写者 1/9/32/64 相对串行多 3.80/8.89/22.23/41.27 µs。还同时改变了负载、轮询与收集成本，不能推导每 CTA 固有代价或 16 CTA 必败。 | 保留少写者、无等待分区和分段流水；SPLIT_V、VSPLIT_WO、QSA_FUSE_MERGE 失败特例保持关闭。 |
| **O-05** | `[默认20/20·整机未证明净胜]` | 128 CTA 分区融合 DOWN + combine + 残差 | `e09ea8fe` 的量化/R1/R2 核分别 19/42/49 VGPR，0 私有内存、0 全局原子。实测 `4f8de896` A1 开 / A2 关：g1_nl 55.73/57.40，b2_288 106.59/111.00，b2_1280 98.66/102.08 tok/s，均 20/20 槽一致。旧 54.81→34.09 µs 原型不含同样的量化及后续 GR，不能换算成整机节省。 | 继续推进。第二版把每列的 16 条 K 分片放在同一 warp，量化按 lane 重排，专家循环不再反复等待整个 CTA。`o20-aUBkkZ/warp{,off}.json`（d6d8e614，FIXED+gu），B2 短 106.72/111.05、长 99.04/102.02；开 19/20（B8 槽 3 首差 101），关 20/20。中间层本就可把 combine 交给下一 GR：对这些层强制融合反而增加单独量化。第三版在 moe_card 前决定归属：`HERD_MUSA_MOE_DOWN_COMBINE` 未设/auto 时，须立刻提交残差才融合；1 强制所有合格层、0 全交给原路径。`35aa0ef9` `boundary` 默认 20/20，G1 57.97、B2 110.84/102.35、B4/B8 137.79/181.19；`deferred` 19/20（B8 槽7@64），58.36、111.27/102.58、137.77/181.64。边界分流收回大部分损失，尚不能声称独立净胜。当前工作区已把 `HERD_MUSA_MOE_DOWN_COMBINE` 的取值收紧为未设/`auto`/`1`/`0` 四态，未知值具名拒绝后 abort（生产合法取值路径数值不变）；zerosync 核硬限 Rows==1||2，门控不得放宽至 rows>2。 |
| **O-06** | `[已撤销原子末班车·整机恢复120.76]` | **P1-2：`lm_head` 末班车吞 `argmax_final`** | **Wave P0 实机复核（2026-12-12）**：前波 `u3_lmhead_last_arriver_finish` 往 `lm_head` 主核塞入 `atomicAdd` 且将 SMEM 顶破 3072B 悬崖（3380–3508B），导致双流 `b2_288` 512-tok 从 109.79 暴跌至 60.22（关开关亦跌至 87.46，死分支原子同样触发 `mp_21` 硬件退化）；**已彻底移除** `lm_head` 核内 `atomicAdd`/`flags`（`decode` 恢复 343 核 `priv=0, atom=5`），同二进制实测 `b2_288` 512-tok 恢复至 **120.76 tok/s**（`wall=8.46s`, `rc=0`, P2P 干净退场，`p1i` `2beed79b`）。② `out_hc_up` 产 CompactX 上游锚点不存在，保持未落地。 | 严格禁止在 `lm_head` 热核内引入任何全局原子（含死分支）或超 3072B SMEM；无原子合并变种仍开放。 |
| **O-08** | `[已裁剪废变种·待压VGPR]` | **P1-1：QSA `q4_prep_5in1` 融进 `imma_mixed4` epilogue** | 2026-12-12 实测 Wave N `QSA_PREP_SINGLE_LAUNCH`/`QSA_PREP_COMPACT` 在 `b2_288` 暴亏 `-9.3..-18.2 tok/s`，**已彻底裁剪**；Wave P2C (`3e18d372`) 实测 `HERD_MUSA_QSA_FUSE_MIXED4_PREP=1` 同二进制 A/B：`b2_288 92.69` (-17.69)、`b2_1280 98.65` (-15.68)、`g1_doc288 46.70` (-7.65)、15/20 exact（`g1_nl@31, doc288a@34, doc288@68, doc1024@38, b8_mix[7]@127`），`ROLE=0/1` 仍为 `52–89 VGPR`（`2664 B SMEM`, `0 priv`, `0 atom`）。未证伪方向：修复 5/20 分叉并压至 `<=64 VGPR` 后重测 | `imma_repack.hip` (`HERD_MUSA_QSA_FUSE_MIXED4_PREP=0`) |
| **O-11** | `[PLE 2→1已落地实机验毕·B4/B8净胜]` | **P1-3 尾项 & 路子 1 剩余零散前导吸收** | **Wave CDM-2（2026-12-12，`gdn_leap.hip`/`seams_qwen4.cpp`，`HERD_MUSA_PLE_FUSED_GATE_CONV` opt-in）**：落地 `leap_q4_ple_gate_norm_conv_verify[_device]` 2→1 融合核（消除 `ple_gated`/`ple_conv_in` 4 次 GDDR6 全局读写与 1 次核发射；device-plan 热核 ELF `63 VGPR, 564 B SMEM, 0 priv, 0 atom`）。2× MTT S80 同二进制 A/B（`fa6ce33f`）：`b4_mix` `145.15 → 145.76`（**+0.61 tok/s**）、`b8_mix` `195.43 → 195.83`（**+0.40 tok/s**，`12/12` 对 `wm10v` exact）；单槽 `G1` 因仅 4 CTA 欠饱和（`56.47→56.14`）已门控至 `slots>=2`。其余首尾零散 norm/quant 前导核仍开放。 | `gdn_leap.hip`, `seams_qwen4.cpp` (`HERD_MUSA_PLE_FUSED_GATE_CONV=0` opt-in, `slots>=2`) |
| **O-12** | `[两种失败特例·原因未定]` | HC U8→U4 | 全 HC U4 曾 0/18 且复读；仅 down 的旧变种也曾在 b2_288 慢 8.88 tok/s 且非 exact。不能仅据开关断言是 up 导致。实际融合入口要求 hc_lr=128 或 256，fused_inj 时有效行数再加 4，不能按 20 行估算。 | 保留 U8 默认；分组、按层保护及标定仍开放。 |
| **O-14** | `[不保证并驻]` | 持久核和无阻塞任务队列 | 见 §6.1 的重负载反例。`MUSA_EXECUTE_COUNT=1` 的 32 CTA 样本只落 21 MP；静态分配 32 CTA 的吞吐不能代替真正的 work-stealing。 | 无全网格阻塞的分段流水仍开放。  返回码 `801` 在本机是通用 `NOT_SUPPORTED` 哨兵，不证明接口缺席（条件图/kernel 参数句柄曾被据此误判，见 O-01/O-02）。|
| **O-15** | `[已测部分开关]` | **CDM 缝合怪·驱动隐藏 env 开关（全部 38 项 `MUSA_PRINT_ENV=1` 盘清）** | **2026-12-12 实机裁决**：`MUSA_PRINT_ENV=1` 导出全部 38 项驱动配置，实测：`MUSA_CDM_PREFETCH=1`、`MUSA_BLOCK_SCHEDULE_MODE={1,2}` 均 `1.00×`；`MUSA_GRAPH_USERQ=1` 与 `MUSA_BLOCK_DISTRIBUTION_MODE=0` **破坏 Copy∥Compute 异构重叠**（`1.23× → 0.99× / 1.08×`）；`MUSA_MEMCPY_PATH=1` 慢至 `708 ms`、`=3` 返回 `rc=801` 假快报错、`=5/6` 仅 `29 µs` 但丢异构重叠。**结论**：不改默认值。真实模型图及 `MUSA_INFLIGHT_SUBMISSION_LIMIT` 尚未覆盖 | 生产保持默认 0 驱动 env |
| **O-16** | `[实测分流：异构1.23× / 同质1.01×]` | **CDM 双队列 / Graph DAG 并发 + Copy Engine ∥ Compute 异构重叠** | **2026-12-12 实机裁决**：① **16-CTA ∥ 16-CTA 同质 Compute 双流实测 `1.01×`（`131.33 vs 132.47 µs`）— 此例没有明显加速，不能反推串行化**；② **Copy Engine (4 MB D2D) ∥ 16-CTA Compute 异构重叠实测 `1.23×`（`85.56 vs 105.07 µs`，隐蔽 ~50% Copy 时间）**！与 `O-03` 无边 Graph 结合可优化跨卡/状态拷贝与计算重叠 | 异构重叠真实有效（已用于 Sym-PP 2-Engine DMA）；Wave CDM-1 (`78f9b63f`) 在 `seams.cpp` 为 `B=2` GPU1 `DeferredStateRestore` 接入专用 `st1_copy` 异构重叠（`HERD_MUSA_CDM_COPY_OVERLAP`），实机 2× MTT S80 同二进制 A/B：`b2_288` 110.64→110.52、`b2_1280` 114.47→114.47（2/2 逐 token 一致，因 D2D 已被延后至 `ev_dr` 后且仅占 ~0.1ms，整机噪声内持平），已设为 opt-in 默认 `0`；**Wave CDM-2（`fa6ce33f`）**将异构重叠扩至 `B=4/B=8` `musa_sym_pp_bgen_mtp_packed_tiktok` 多槽 `DeferredGroupStateRestore`（`HERD_MUSA_CDM_PACKED_COPY_OVERLAP` opt-in），与 `DRBT` 批草稿并行，同二进制 A/B：`b4_mix` `145.15 → 145.88`（**+0.73 tok/s**）、`b8_mix` `195.43 → 195.32`，`12/12` 逐 token 一致；同步验证路线 A `HERD_MUSA_CDM_G1_ASYNC_KEEP=1`（`g1_nl 56.47→57.03` 但 3/4 exact、pos@50 竞态，保持 opt-in 关闭）与路线 D `4×uint32` 拆载实验（未破 `68/67` VGPR 且 `b8_mix -2.25 tok/s`，已回退恢复 128-bit `uint4`，仅保留 `U3 DOWN` `uint32_t` offset 降 `sreg 89→85`）。 |
| **O-17** | `[异矩阵1.06×已证]` | 核内/跨核预热 | 重复读取同一矩阵不等于预取下一块不同的矩阵。历史跨矩阵 2-deep 冷读 358.2 GB/s，已用在 C-D09/12。**Wave CDM-1 实机完结（2026-12-12）**：两块独立 2MB 矩阵 `W_A != W_B`，4-warp 预热 `W_B` ∥ 4-warp 计算 `W_A` 实测 `158.88 µs` vs 顺序 2 核 `168.84 µs`（**`1.06×` 净胜，-9.96 µs，逐元素 exact PASS**）。 | `tools/musa_cdm_closed_loop_probe.cpp` (`run_o17_distinct`) |
| **O-18** | `[已有失败特例·变种待探]` | 低位权重解码 | 18.87M 权重合成负载：U4 28.67 µs，常量表 IQ2_S 原型 56.30 µs，零表 U2 原型 27.28 µs。1.05× 是一次比较，不是单行加速比上界，更不是等质量结论。 | U3 专家打包为 uint4，旧 prefill GU/DOWN 却按分散 uint32 读取，lane 0 的第 2 个字读到 128 而非 1。改用与 decode 相同的 128 位读取；N3 的真实打包→GU/DOWN 尾块、5 行、分组和乱序散射主机校验通过；旧地址变异两核均失败。尚非 U3 模型质量验收。低位原生路线仍开放。 |
| **O-19** | `[已有失败特例·变种待探]` | **PREFETCH 深预取（3-deep / 4-deep 在不跨 48-VGPR 档前提下）** | **失败特例**：512T 核硬加 4×`uint4` 4-deep 跨过 VGPR 悬崖从 `358.2` 跌至 `202.5 GB/s`。**未证伪变种**：在 `<=48 VGPR` 轻循环体（128T/CTA 或 `uint2`）上验证 3/4-deep | 仅测过 512T 超寄存器 4-deep 版 |
| **O-20** | `[主核压档·换序末槽未闭环]` | 高并发融合与寄存器压力 | O1 R1 argmax 88→46 VGPR；O2 GR R2 43–57 VGPR。O3 去掉 `qr[4]` 加限制展开后 `e09ea8fe` 单/双 token window split 仍为 96/101 VGPR；源码形状不能代替 ELF。 | `o20-aUBkkZ`、`4f8de896`、O5=0：单改 SUBR2_LAYOUT=gu，B4 138.53（4/4），B8 177.45（7/8，槽 7 第 20 个零基位置 26→13）；加 FIXED 为 137.69/181.07，20/20。R2_LAYOUT=off 的 B2 为 109.66/101.26，慢于 A2。同一 FIXED+gu 关融合在 d6d8e614 再得 20/20，B4/B8=137.86/181.28。第三版曾将 SUBR2_LAYOUT=gu 和 FP16_FIXED=1 组合试作默认（代码现已把二者落为未设即生效的默认，并对未知取值具名拒绝/abort，不再静默回退），R2 规约仍按 0..15 左结合，每批展开五次。倒序末槽首差仍未闭环（见下）。`35aa0ef9` 首臂 20/20，`boundary.elf.json`：decode 343 个核均 priv=0，但有 5 个含原子，不能称全表零原子；warp DOWN R1/R2 47/55 VGPR，GR R2 43–57，非 inline argmax R2/R4 98/115，window_hot/window2_hot FP32 96/101，DP4A 94/93，未达 64。GR 步幅须容纳真实输出（如 256+4 个注入分量要 pad 至 320，不能仅查 64 对齐），三种入口都必须在发射前检查。`e41f0f45` 把 full/range 共四次 dp12 复用为单个 128 位解码点，R2/R4 98/115→56/72，B4/B8 144.26/194.66，19/20（B8 槽3@120）。B8 各臂的偶发差异集中于组尾槽 3/7，`streamrot` 轮移/逆序/原序 24/24，同提示复制八槽仅槽 3@126 异常。`dualbyte.transfer`：生产 DMA 发送/接收 1600 帧、60620800 个变动字无错，未覆盖全模型并发。`c95323b0` 四行非 inline 每 16 lane 协作装入当前页，full/range 均 64 VGPR、2772 B SMEM，无私有内存与原子。`q16default.json`（8618f2a0，默认未量化查询）B4/B8=145.59/196.52，20/20；`q16rot` 倒序 B8 槽7@64 首差，换位的是原槽0输入，另三种顺序全对。`f1358931` 清理 IMMA 非供给 lane 后，原序 20/20，B4/B8=144.56/194.54；倒序仍有槽3@127（原提示4）首差。不能归因于未初始化操作数。额外 D2H 观测、组 0 改绑首槽时，`frames.txt` 记录 610 帧两端逐字相同，32/32 槽匹配；观测会改时序，不能据此排除 DMA。独立资源目标仍红：GR R4 / UP 部分 68–82、U3 专家去重 67–82、QSA PREP 至 89、窗口 96–104 VGPR；可选 fused merge 仍有原子。  本波复测（md5 057ee57b，wave-remote1/wave-remote2 证据）：ELF 审计 decode 343 核 priv≠0 为 0、atom≠0 5（同基线）；window2_hot 实测 true/false=97/101、window_hot<Split> 94–104、skinny_seqs 102–104，≤64 门仍红（守卫改动未降 VGPR，常驻账下限约 52–56+双段共存，须物理拆核路线）。512 完整口径与 f1358931 基本持平（MTP 单流 63.25/双流 109.65、NoDraft 54.98/93.58，p95 47.03·31.76·34.07 与 18.75·20.42·20.30ms）；换序首跑四序 32/32 全对——单次复跑通过≠归因关闭，历史偶发仍需双跑/多跑取证，本条继续 OPEN。 **Wave P1 (`2beed79b`)**：实现 256T 1-warp-per-head QSA 核群（`HERD_MUSA_QSA_256T`，6 核全达 `61–64 VGPR, <=2752 B SMEM, priv=0, atom=0`，较旧 128T 降 33–43 VGPR），但同二进制实测因 `#pragma unroll 1` 标量 K-dot 与 `Tile=8` 双倍屏障全线慢 `-2.5..-10.3 tok/s` 且 1-ULP `Tile=8` 规约漂移（0/20 exact），已设为 opt-in 默认 `0`。 **Wave P2C (`3e18d372`, 0-extra-env 默认)**：U3 MoE GU/DOWN 与 U4 GU 升级 `__launch_bounds__(256, 4)` + U3 DOWN `m_inv` 环外提升与 Shared 路径瘦身；实机 2× MTT S80 128-tok **`b4_mix 145.11`**（+0.55 vs `f1358931`）、**`b8_mix 195.76`**（+1.22 vs `f1358931`）、**`b2_1280 114.33`**（+11.91 vs `f1358931`）、**`g1_doc1024 50.63`**（+1.21 vs `p1i_off`）、`b2_288 110.38`（`rc=0`, P2P 干净）；512-tok `b2_288` **120.76 tok/s**。下一攻关：U3 DOWN `<R,true>` `67→<=64`、GR R4 `68→<=64`、U3 GU `69/82→<=64 VGPR`。 **Wave CDM-3（`300bd7de`）**：拆 Shared 路径使 `U3 DOWN <2/4/8,false>` 实达 `64 VGPR`、`U3 GU <2,false>` 达 `63 VGPR`（`B2` 净胜 `+0.15..+0.41 tok/s`，`16/16` exact），同时定位 `U3 GU <4/8,false>` 仍为 `76 VGPR` 的根因——外层 `for (off=0; off<tot_cnt; off+=2)` 迫使 `weight/meta` 等基址跨 `project_chunk` 存活（`R==2` 无外层循环即 `63 VGPR`）；下一攻关：压 `U3 GU <4/8,false>` `76→<=64 VGPR` 及结合全阶段耗时剖析锁定 #1 墙钟热点。 **Wave CDM-4 全阶段剖析 + GDN 512T 主力核 2-CTA/MP 实机突破（2026-12-12，`f9e37069`，0-extra-env 默认生效）**：① 实机 `HERD_MUSA_PROFILE_STAGE=1` + `HERD_MUSA_BGEN_PROF=2` 揭穿头号热点：`Qwen4-35B-A3B-UD-IQ2_M` 实际装入 **`0 U3_g256 + 41 U4`** 专家，且 **30 层 GDN 占全模型 GPU 时间 ~40%（`11.05 ms`：`GPU0 6.31 + GPU1 4.74 ms`）**，远超 Routed MoE（`6.92 ms`）与 QSA（`5.52 ms`）；同时 `gdn_leap.cu.o` 全表扫描发现主力 512T 核 `seqs4`/`seqs8`/`head32_512` 均处 `128–152 VGPR`（仅超 `mp_21` 512T 双驻留 `124 VGPR` 悬崖 `4–28 VGPR`，跌至 1-CTA/MP）。② 在 `features/leapquant-v3/src/gdn_leap.hip` 中将 `raw_fp16_dot8_decay` 延迟装入 `kb`、收缩 `d_inner/row_n/z_row_stride` 至 `uint32_t`、延迟 `z_val/on_val` 至屏障后、串行化 4 组 `dot8`/`update8_dotq` 临时生命周期并升级 `__launch_bounds__(512, 2)`：`seqs4<true/false,false>` 与 `seqs8<true/false>` 全部压至 **`123/115 VGPR, priv=0`**（**2-CTA/MP = 1024T/MP 驻留翻倍，零 LMEM 溢出**）。③ 2× MTT S80 同口径实测（`f9e37069`, 0-extra-env 默认，`rc=0`, P2P 干净）：**`b4_mix 147.32 tok/s`**（`+1.67` vs CDM-3 `145.65`、`+2.17` vs CDM-2 `145.15`，`4/4` 对 `wm10v` exact）、**`b8_mix 196.22 tok/s`**（`+0.58` vs CDM-3 `195.64`、`+0.79` vs CDM-2 `195.43`，`8/8` 对 `wm10v` exact）、`g1_nl 56.48`、`g1_doc288a 54.93`、`g1_doc288 54.49`、`g1_doc1024 49.82`、`b2_288 110.54`、`b2_1280 114.56`；叠加 `PACKED_COPY_OVERLAP=1 + PLE_FUSED_GATE_CONV=1`（`gdn2cta_bc`）得 `b2_288 111.01`, `b4_mix 146.45`, `b8_mix 196.24`, `19/20`（`b8_mix[3]@102`），故二者仍保持 opt-in `0`。下一攻关：① 清理 `head32_512<FIXED_ROWS=2>` 剩余 1 寄存器（`p=4→0`）及压 `imma_mixed2_gdn_conv_gates_rN<4>` `81→<=64 VGPR`；② 消除 `B8` `emit_keep (469 µs) + st0_enq (298 µs) = 767 µs` 关键路径气泡；③ 压 QSA `ov_saw_skinny` (`5.52 ms`, `96–104 VGPR`)。 **Wave CDM-5A/5B（2026-12-12，`0fd201be`→`3cb44040`，0-extra-env 默认生效）**：① 实机 `HERD_MUSA_PROFILE_STAGE=3` + `HERD_MUSA_PROFILE_GDN=1`（`profgdn`, 12/12 exact）完成 `B4/B8` 全景 X 光：`b8_mix` 单卡 22 层 GPU0 总耗时 `31.71 ms` 中，`17×GDN_head=17.44 ms`（其中 `gdn_core=0.463 ms/L` → `7.87 ms`，`hc_attn+hc_ffn+moe_router=0.567 ms/L`）、`5×QSA_head=6.13 ms`、`22×Routed MoE=9.74 ms`、`22×Shared=0.39 ms`、`22×Tail=0.43 ms` — **GR (`hc_attn+hc_ffn`, 全为 `U8`, `hc_lr=256`, `4.23 MB/call × 44 = 186 MB/beat`) + router 合计 `~12.5 ms/beat`（38.5%）为当前头号结构性瓶颈**。② **反面实证（Wave CDM-5A `0fd201be`）**：将 `imma_gr_finish_up_gate_mean_32x256_rN` 与 `norm_down_r4`/`moe_combine_norm_down_r4` 的 `uint4` 双缓冲 ping-pong 改为单字串行虽将 VGPR 压至 `121→64 / 81→58 / 74→59`（4-CTA/MP），但丧失内存延迟隐藏导致 `b4_mix 147.32→144.64`（`-2.68`）、`b8_mix 196.22→194.70`（`-1.52`），已立即回退；**铁律**：`mp_21` 压缩 VGPR 绝不能牺牲 K-loop `uint4` 预取重叠。③ **默认转正（Wave CDM-5B `3cb44040`, 0-extra-env 默认）**：扩展 `imma_mixed_u4u8_decode`（`mixed2/3/4/5_u4u8_rN<4>` 经 ELF 审计全部 `58–60 VGPR, priv=0` 4-CTA/MP）支持 `rows in 5..8`（`HERD_MUSA_MIXED_R8` 默认 ON，opt-out `=0`），2× MTT S80 实测 **`b8_mix = 197.57 tok/s`**（历史新高，`+1.35 tok/s` vs CDM-4 `196.22`，`8/8` exact）、`b2_288 110.58`、`b2_1280 114.84`、`b4_mix 144.91`（`4/4` exact），`rc=0`，`p2p_after == p2p_before`。④ **Wave CDM-6（+20..+30 tok/s 结构性主攻方向）**：(a) `GR_DOWN` `r8` 真 8 行权重共享（消除 `pgrid.z=2` 对 `2.13 MB U8 w_down` 的 2× 重读 `-93.7 MB/beat` 及 `17×` 冗余 `moe_combine`）；(b) `mixed_u4u8_r8` 真 8 行单次读权（消除 `grid.y=2` 权重重读）；(c) `Routed MoE`（`9.74 ms`）与 `QSA`（`6.13 ms`）高 VGPR/带宽突破；(d) 消除 `b8_mix` 主机侧 `emit_keep (455 µs) + st0_enq (278 µs)` 气泡。 **Wave CDM-6A/6B（2026-12-13，`befe0d83`→`2179b80e`，0-extra-env 默认生效，史诗级 `+30 tok/s` 突破）**：① 实机 `HERD_MUSA_PROFILE_GR=1`（`2750a759`, capture-guarded）证实全模型 GR 权重 100% 为 `U8`（`hc_lr=256`, `4.23 MB/call × 44 = 186 MB/beat`），且旧 GR 独占 GPU0 `11.26 ms`（`n=4`, 53.4%）与 `14.32 ms`（`n=8`, 45.2%）。② **Wave CDM-6A (`befe0d83`)**：新增 4 个超低 VGPR + 满 `uint4` ping-pong GR 核（`imma_gr_prep_norm_quant_kernel` `40–43 VGPR`, `imma_gr_down_prequant_rN_kernel<4/8>` `42–45 VGPR, sm=2836 B`, `imma_gr_finish_lo_quant_kernel` `22 VGPR`, `imma_gr_up_gate_mean_128cta_rN_kernel<4/8>` `22–31 VGPR` vs 旧 `121 VGPR`，全 128 MP 满载、`priv=0, atom=0`），彻底消除 17× 冗余 `moe_combine`/RMSNorm 与 `w_down` 2× 重读（`-93.7 MB/beat`）。2× MTT S80 实测：`HERD_MUSA_GR_FAST=1` **`b4_mix = 159.64`**、`b8_mix = 217.75`（`+21.53` vs CDM-4, `12/12` 0-ULP exact）；单开 UP (`=2`) `151.27 / 208.32`（`12/12` exact）；单开 DOWN (`=3`) `154.23 / 205.81`（`12/12` exact）。③ **Wave CDM-6B (`2179b80e`, 0-extra-env 默认生效)**：将 `HERD_MUSA_GR_FAST=1`（`MIN_ROWS=2`）转正默认，并在 `imma_repack.hip`/`seams.cpp` 新增真 4/8 行单次读权 `imma_mixed{2..5}_u4u8_prequant_rN_kernel<4/8>`（ELF 实测 `49–53 VGPR <= 64, priv=0, sm=2580 B <= 3072 B, atom=0`，4-CTA/MP 满载，彻底消除 `b8_mix` 上 `wqkv+wz+ba/wq+wk+wv` 的 `grid.y=2` 2× 权重重读与 320–512× 冗余 FP32 量化，`HERD_MUSA_MIXED_PREQ_MIN_ROWS=3` 默认生效）。2× MTT S80 0-extra-env 默认全套实测（`2179b80e`, `rc=0`, P2P `{0:[14196,16335], 1:[14196,16335]}`）：**`b8_mix = 225.52 tok/s`**（`prof3` 臂 `226.89`, `sk4_preq5` 臂 `226.40`，较 CDM-4 `196.22` **`+29.30..+30.67 tok/s`**，较 `wm10v` `170.29` **`+55.23..+56.60 tok/s`**，**`8/8` 0-ULP exact**）、**`b4_mix = 161.60 tok/s`**（`prof3` 臂 `163.32`，较 CDM-4 `147.32` **`+14.28..+16.00 tok/s`**，**`4/4` 0-ULP exact**）、**`b2_288 = 118.22`**（`+7.68`）、**`b2_1280 = 121.42`**（`+6.86`）、**`g1_nl = 58.04`**（`+1.56`），`VERDICT 12/20`（`b4/b8` `12/12` exact，与 CDM-4 一致）。反面实证：`GR_DOWN_SPLITK=8`（136 CTA）因 8 CTA 溢出至次波且 80 KiB raw partial 归约反慢至 `212.92`，已彻底移除。④ **新 #1 瓶颈（`cdm6b_prof3` `STAGE=3` 实测）**：`n=8` GPU0 `17×GDN` 已由 `17.44→14.02 ms`、`5×QSA` 由 `6.13→4.86 ms`；当前头号瓶颈已转移至 **`22× Routed MoE (U4) = 9.72 ms`**（主核 `u4_moe_decode_gu/down_dedup_subr2` 处于 `79–98 VGPR` 仅 2-CTA/MP 驻留！）与 **`22× wo` (`imma_u8_c64_direct_decode_kernel<2>` 仅 64 CTA × 128T，50% MP 闲置)**，下一波 Wave CDM-6C 直击这两大热点！ |
| **O-21** | `[默认稳定·DP4A质量未过]` | 多行 HWR / GDN / QSA | 恢复 LM head 后 `d9711278` 仍 HWR；R4 MoE combine + norm down 独立同步返回 700，之后的超时不能当新证据。撤去 R4 门值预读及计数器寄存器约束后，`4f8de896` 默认窗口完成 4 臂；未单独证明哪条改动是原因。`MUSA_LAUNCH_BLOCKING=1` 会人为卡住先发的 split lm_head 等待，定位时必须关 split。 | `o5_ab_20261212.json` A3 FIXED+gu+SEQS4 16/20，B4 首差 9/3/18/5；A4 FIXED+gu+DP4A 0/20。两组都混杂，不作独立归因，`35aa0ef9` 单独开 DP4A，B2_288 110.84→103.41，B2_1280 102.35→110.84；8 个槽均有分叉，不能用生成速度代替质量。`coldquality.json`（35aa0ef9，doc_1280_a，--no-draft --lookup 0 --follow 固定24步，按 ID 对齐 248320 个 %.6g 概率）：KL(off‖on) 均值 0.0162922 > 0.01，最大 0.060223，top1 23/24，**质量未过**。两臂 10240 专家全驻留；非多流窗口验收。继续用双字节重组 16 位查询的整数点积；极小峰值如 2^-114 可使 32767/am 溢出，先等比上移指数再取倒数；2^-149 × 2^32 仍不足，需乘 2^64。`8618f2a0` 的双字节 opt-in，`q16quality.json` 同口径 KL 均值 0.0156044、最大 0.05477、top1 22/24，**仍未通过**；B2 短/长 106.14/95.79，均慢于默认。仅提高查询位宽不足以解决。SEQS4 和 DP4A 均不自动开启。  冷段 DP4A 量化入口已加非有限守卫（inf/NaN lane 隔离为 0、有限路径不变），该守卫不改变质量红线：两轮 KL 仍未过，仍保持 opt-in 不得默认。|
| **O-23** | `[真机实证·清剿进行中]` | `mp_21` 三条硬件税：`__shfl_*`=集群互斥、`__ballot_*`=串行分支树、标准数学库=软件巨展开 | `mcc 4.3.0` + `llc -march=mtgpu -mcpu=mp_21` 真实 MIR：`__shfl_xor_sync` 与 `__shfl_down_sync` 展开**完全相同**（`MUTEX_LOCK_CLUSTER → [BIT_LUT_XOR] → LM_STORE_B32 → LM_LOAD_B32 → MUTEX_REL_CLUSTER`，22 MIs、532 B 隐式 SMEM）；`__ballot_sync` 展开 16+ BB 的 `MTGPU_BRANCH_CC` 树、`__all_sync` 另带 `bb.5.Flow255 / bb.8.Flow254` 回边；`powf` 381 MIs/53 BBs/14 VGPR/70 SREG、`rsqrtf` 45、`logf` 65、`expf` 34、`__expf` 27、`a/b` 与 `__fdividef` 同 27 MIs。真机微基准（`/tmp/probe_x/hw_probe{,2}`）：32-lane 规约换 SMEM 树 `394.01→90.66 µs`（**4.35×**）、GDN 4-lane `72.85→35.70`（**2.04×**）、QSA `ctx=1280` 单层 80 CTA `197.43→115.69`（**1.71×**）、`pow 2.97× / log 2.83× / rsqrt 1.71× / exp 1.35×`。 | 全仓 **1,193 处 `__shfl_*`**（`imma_u4_experts` 418、`imma_repack` 404、`gdn_leap` 138、`imma_gr_u4_asym` 130、`attention_overhaul` 83、`saw4` 20）与**残余 5 处 `__ballot_sync`**（`imma_repack.hip:12252,12392,12421,12457`、`attention_overhaul.hip:2446`）尚未清剿；Wave X1 已落地 `herd_musa_fast_math.cuh` 与 0-Ballot `q4_qsa_topk_musa_kernel`（§7.12.1/§7.12.5），整机净收益**未实测**。另：`CF-06/07/08` 属硬件观测，按 §6.4 铁律**不得**写入 CLOSED-FALSIFIED 表。 |
| **O-24** | `[已有失败特例·变种待探]` | **DFlash-2 双流 `B=2` 压过原生 `MTP --lookup 0`（含 `4B U8_G32`、`FAST_DF2_GRAPH`、`split=25/26`、词表裁剪、`a+b=16` 与树验证）** | **已实证默认 OFF 的失败/负收益特例（严禁草率进 CLOSED-FALSIFIED）**：① `HERD_MUSA_FAST_DF2_G32=1`（`4B/8B` per-32 U8）：`x55_ab` 实测 `PROF_AVG 7.651 ms` 慢于 `per-row 6.311 ms`（`+1.34 ms`, `layers +1.036 ms`），且仅 `math` 接受率更高（`+4.7 pp`），`code`/`doc288` 反输（`71.2% vs 75.0%`、`62.9% vs 64.7%`）；仅测 `G=32`，**`G64/G128` 与仅 `fc.weight` 分组未测**。② `HERD_MUSA_FAST_DF2_GRAPH=1`：`x52` 实证 `0-diff` 但双流跨流排空拖慢 **`127.21 → 91.70 tok/s (-28%)`**；单流/无争用独立流未测。③ `DF2_DUAL`（`4B G32 nd=3`, `split=22/24`）在 `x55_ab` 同二进制 `math+code` 为 **`101.37–106.56 tok/s`**，输给原生 `MTP --lookup 0`（**`143.43 tok/s`**；`doc_288` `125.70`）；`--lookup 3 + SUFFIX=1` 亦输给 `MTP --lookup 0`（`math+code 135.69`、`doc_288 121.62`、`repeat 122.72`）。④ `split=25` 在默认 `2400 MiB` reserve 下 GPU0 回退 `5990/6400` 专家并崩溃退出，**非有效性能对比**。**未证伪变种**：`per-row` `DF2_DUAL` + `--draft-vocab 32768/65536`（压 `head 1.34 ms`）+ `HERD_MUSA_U4_RESERVE_MIB=1024` 测 `split=25/26` + 仅选 `nd=3 (r4)` / `nd=7 (r8)`（避开 `nd=4/5/6` 掉入 `r8` 半空悬崖）+ `dr` 压至 `<2.5–3.0 ms` + `TP+EP=2` 合并 `a+b=16`（仅测过 `wlen=2` 输给 `PP=2`）+ 树状父指针验证（当前 `gdn_leap`/`attention_overhaul` 尚无树索引）。 | `musa_fast_dflash2.hip`, `seams.cpp`（默认均 `OFF`: `HERD_MUSA_FAST_DF2_G32=0`, `HERD_MUSA_FAST_DF2_GRAPH=0`, `HERD_MUSA_DF2_DUAL=0`） |

---

### 6.2.1 `f1358931` 实测验收边界（2026-12-12）

- **默认可用性**：同镜像 8 场景各 128 token、20/20 槽与参考逐 token 相同；但 B2_288/B2_1280 为 110.96/102.42，**低于**历史 M10‑V 的 115.68/106.40。B4/B8 为 144.56/194.54，高于历史的 134.03/173.38。不能把四个档合并成“整体提速”。
- **512-token**：同镜像 MTP 63.11 / NoDraft 55.00 tok/s（单流），109.79 / 93.40（双流合计）；1536 个 token 逐 token 一致。MTP p95 间隔 46.82 ms 高于 NoDraft 18.75 ms，吞吐提升不等于尾部延迟改善。
- **换序**：`operandsrot.json` 31/32，倒序时一个组末槽在 127 号处首差；普通序 20/20。`bindcheck` 诊断（第一组两卡在表构造后改绑首序列、不额外回读）6 种排列 6/6 全部一致，仍不足以解释或关闭反序特例。
- **独立资源门槛（真实 ELF，不降线）**：N10/N11/N12A/N14D/N18A1/LM 主机测试 44 项全过；N4A ELF 通过；N1、N3、N5A、N2、O3 的资源断言未通过。N3 活跃的 LM head R2/R4 为 56/64 VGPR 已过，失败项是 U3 专家去重核（67–82）；O3 的 `window2_hot` 实测 97/101、`window_hot<Split>` 96、`ov_saw_skinny_seqs` 103/104；N2 匹配的 fused-hot 变种还含 1 个原子。仍不能写成“全核 ≤64、零原子”。
- **冷却段 DP4A**：仅作为显式 opt-in；单行固定 24 步的全词表概率比较两次均未过质量线（int8 均 KL 0.01629，16-bit 重组的 0.01560；上限 0.01）。它不阻塞独立开发，但**不得作为默认或质量通过**。
- **未完成**：整机 B8 反序末槽归因；`ov_saw_skinny_seqs`、`window_hot` 的 ≤64 VGPR；QSA 冷段的质量修复；262k 满载与双流 65k/131k 的完整口径。

---

### 6.3 CLOSED — DELIVERED 表（`C-D01` ~ `C-D18`：已交付默认开启 — 严禁回退）

| ID | 黑话 / 思潮代号（所属 Wave） | 实质方案与源码落点 | 默认开关状态 | S80 真机实证收益 |
|---|---|---|---|---|
| **C-D01** | **对称 PP=2 Direct DMA + Tik-Tok**（Wave F5.1） | `musa_sym_pp.{hpp,hip}` + `seams.cpp`：2-Engine Direct DMA D2D + Late-WaitFlag + burst=64 连续 Tik-Tok + Whole-Pass 0-LMEM MUSA Graph | `HERD_MUSA_SYM_PP=1`（默认 ON） | 双卡 `B=2` Tik-Tok 效率 97–98%，彻底打破 PCIe 同步气泡 |
| **C-D02** | **Contig64 U4/U8 IMMA Roofline + 混合投影 + CompactX + Deferred `moe_combine`**（Wave F5.1 / G / H） | `imma_repack.hip`、`imma_u4_experts.hip`、`seams.cpp`：离线原地重排无移位 Contig64、`rows<=2` 无符号 `__dp4a`、`rows>=3` Native IMMA、1-launch `imma_mixed2/3/4/5`、`PendingMulSigmoid`、4-lane shfl epilogue、跨层延迟 `moe_combine`、跳 40 层 `moe_router` D2H | `HERD_MUSA_IMMA_REPACK/U4_DENSE/ALL_U4/SHEXP/ROUTER=1`（默认 ON） | W1 从 `none` `7.26 tok/s` 推至 `47.9 tok/s`（6.59×） |
| **C-D03** | **Zero-LUT `U3_g256` + 路子 1 尾端融合在线 Softmax/Argmax**（Wave I / K / L2A） | `imma_u4_experts.hip`：3-bit 对称奇量化 `(2u-7)` 无 LUT + 2-deep `u3_stream128_u4` + 融合在线 softmax/argmax（`r1`/`rN<2,4>`/`r8` + `logical_n_out_override`），消 `lm_head` 2 MiB logits 往返与上游 `likeliest` | `HERD_MUSA_U3_DENSE=1`, `HERD_MUSA_LMHEAD_FUSED_ARGMAX=1`（默认 ON） | `lm_head` `720→507 µs (392 GB/s)`，W2/W4/W8 单遍读 199 MB 权重 |
| **C-D04** | **Wave J Copy-Speculative `--lookup` 全图化**（Wave J） | `seams.cpp` + `gdn_leap.hip` + `saw4.hip` + `attention_overhaul.hip`：`Engine::window(2..8)` 全图化 + 0-LMEM 多行窗口核 + 5-in-1 QSA prep | 默认 ON（`--lookup N` 触发） | 重复/编辑域最高 `76.7 tok/s`（1.55×），`B=8` 最高 `170.0 tok/s`，0 LMEM |
| **C-D05** | **黑科技 1 + 路子 2A（半程）：Raw-FP16 32-CTA 寄存器常驻 GDN**（Wave K / L4A / L5） | `gdn_leap.hip` + `seams_qwen4.cpp`：`32×512T` 全寄存器 `__half2` state 消除 LeapQuant 编解码税；Wave L4A weak-link `herd_imma_has_u4_dense` 跳过 30 层死 `wo_q8`（P1-4）；Wave L5 `conv_l2_gates` `65→64 CTA` 折叠 `alpha/beta` 消 30 层尾波 | `HERD_MUSA_GDN_RAW_FP16=1`, `HERD_MUSA_GDN_SKIP_WO_Q8=1`（默认 ON） | 相对 `HERD_LEAP=0` 避开 `-6.5%` 倒退，0 B LMEM，0-ULP 一致 |
| **C-D06** | **黑科技 2：QSA 128-slot H128-FP16 热尾巴双速 KV + `splits==1` 零原子**（Wave K / L5 / M4-A） | `saw4.hip` + `attention_overhaul.hip`：最近 128 slot FP16 热尾 + 64-row 边界批量刷盘归档 SAW4 + 模板化 0-LMEM 冷热两段扫描 + `QsaFuseMode::kDirectSplit1` 零原子直写 WHT128 | 默认 ON（`HERD_TQ_KV=saw4k4v` 下生效） | 0 B LMEM，消短上下文 `ov_saw_skinny_merge` 核 |
| **C-D07** | **黑科技 4（用户改版）：全量零移位 Contig64 U4 专家 + Fisher-Yates 随机打乱**（Wave K） | `imma_u4_experts.hip` + `seams.cpp`：全部 40 层 + `blk.40`（10,496 专家）加载时全部打成零移位 Contig64 U4 并按每层 `splitmix64` 物理随机打乱消除通道冲突 | `HERD_MUSA_U3_EXPERTS=0`, `HERD_MUSA_PERMUTE_EXPERTS=1`（默认 ON） | 加载 ~45s（从 87s 压回），随机打乱 + 双缓冲提速 `+28.4%`，GPU1 余 ~3.8 GiB |
| **C-D08** | **黑科技 5A & 黑科技 6（单流 + 双流 B=2 原生 MTP 全栈）**（Wave K / L3 / L3B / L5） | ① `--layer-split 21/22` 非对称切层；② `HERD_MUSA_DRAFT_DENSE_U8=1`（守住 `blk.40`/`nextn.eh_proj` 无损 U8）；③ Wave L3 Whole-Draft MUSA Graph（29 nodes, 0 LMEM）；④ Wave L5 `HERD_MUSA_MTP_FAST_PICKS=1`；⑤ Wave L3B `BGEN B=2 --batch-mtp` Cross-Step 连续 Tik-Tok + MTP（`picks=true` 融合 8B Argmax） | `HERD_MUSA_DRAFT_DENSE_U8=1`, `HERD_MUSA_DRAFT_GRAPH=1`, `HERD_MUSA_MTP_FAST_PICKS=1`, `HERD_MUSA_BATCH_MTP=1`（默认 ON） | 纯 MTP `59.30 tok/s`（`c3cfb6e`）；`BGEN B=2 --batch-mtp` 纯 decode `+50.0%` |
| **C-D09** | **PREFETCH 2-deep 基础 + 48-VGPR 乒乓 + U8-first + 原位专家去重**（Wave L1 / L4 / L5） | ① 144-CTA `down_fw256_r128` 2-deep（`<=44` VGPR）；② 64-CTA 2-deep `gr_norm_down`、`gr_finish_up`、32-CTA `router` SK8、64×512T SK4 `O-proj`、`imma_mixed2..5`；③ `PLE lin_pair` 3→1；④ `MIXED_U8_FIRST=1`；⑤ `MOE_DEDUP=1` | `HERD_MUSA_MOE_DOWN_MODE=1`, `HERD_MUSA_MOE_DEDUP=1`, `HERD_MUSA_MIXED_U8_FIRST=1`（默认 ON） | W1 `51.0 → 53.64 tok/s`（+5.2%），全图 0 B LMEM |
| **C-D10** | **Mystery 2：GPU1 显存泄漏与退出 `rc=-6` 根治**（Wave L5） | `seams_cuda.cpp:destroy(Engine*)` 串联 `herd_musa_pre_engine_destroy` + 幂等 `herd_musa_sym_cleanup_all` + 静态缓冲释放，严格偏序销毁并抑制 P2P-touched `e->st_` 销毁 | `HERD_MUSA_SKIP_P2P_STREAM_DESTROY=1`（默认 ON） | 连续数十轮压测全 `rc=0`，双卡恒定 `14196/14196 MiB` 0 泄漏 |
| **C-D11** | **原 `O-07`：30 层 GDN `conv4+SiLU+past+alpha/beta` 零屏障融进 `imma_mixed2` + Warp0-32T `ba`**（Wave M1 / M10-D / M10-S4A） | `imma_repack.hip` + `seams.cpp` + `seams_qwen4.cpp`：单流 `r1..r4` 零屏障/零原子 epilogue 融合直砍 30 核，叠加 S4A `G=1` 192-CTA Warp0-32T 8× 并行 `ba`（`r1/r2` 仅 `30/58 VGPR, 2644 B SMEM, 0 priv`） | `HERD_MUSA_GDN_FUSE_CONV_EPILOGUE=1`, `HERD_MUSA_GDN_MIXED2_GROUP=1`（默认 ON） | 实测 `wm10s2s4:Arm7` 全 8-case 20/20 EXACT，`g1_nl` 首次破 **`60.46 tok/s`** |
| **C-D12** | **原 `O-09 + O-10`：`MoE_GU` 0-VGPR 2-deep + GR/U3 全系 2-deep 补齐**（Wave M2 / M10-U2） | `imma_u4_experts.hip` + `imma_repack.hip`：`MoE_GU` `g`/`u` 交错乒乓 2-deep、`gr_fused_moe_combine_norm_down` 2-deep、`imma_u3_g256_dense_rN` 与 `r8_argmax` 2-deep 预取全补齐 | 默认 ON（0 B LMEM） | 全套 `B=1/2/4/8` 20/20 0-ULP EXACT，贡献 `b8_mix` 破 **`173+ tok/s`** |
| **C-D13** | **原 `O-13`：`BGEN B=4/8 --batch-mtp` Packed Tik-Tok + `DRBT`/`DRW2`/`DRWB` 4 槽 Ring**（Wave M4–M10-N3 / U1） | `seams.cpp` + `seams_cuda.cpp`：解除 `B=2` 硬编码，落地 `BGEN_MTP_PACKED=1`、`DRBT` (`0x44524254`) 隔离、`DRW2` 2-step 草稿图、`DRWB` 批量提交图 + 4 槽 `MusaDraftRowsHrRing`（修 `q4store` `kv_width`）、`Engine::copy_seq` TCO 修复、`MUSA Graph 768 MiB LRU`、Wave M10-U1 Packed R3a 延迟 `state_` D2D + row0 preload | `HERD_MUSA_BGEN_MTP_PACKED=1`, `HERD_MUSA_BATCHED_DRAFT=1`, `HERD_MUSA_BATCHED_DRAFT_ROWS=1`, `HERD_MUSA_DRW2_GRAPH=1`（默认 ON） | `b4_mix` `81.72 → 134.03 tok/s`（**`+64.0%`**），`b8_mix` `88.89 → 173.38 tok/s`（**`+95.1%`**），12/12 EXACT |
| **C-D14** | **原 `O-22`：双卡协同切分 199 MB `lm_head`（仅传 8B Argmax，反证 `CF-05` 反向不等式）**（Wave M1–M10-G） | `musa_sym_pp.hip` + `imma_u4_experts.hip` + `seams.cpp`：GPU0/GPU1 各算半个词表（100 MB），跨卡仅交换 8B `(token, prob)`，覆盖单流主路 `r1..r4` 与单流 `blk.40` 草稿 | `HERD_MUSA_SPLIT_LMHEAD=1`（默认 ON） | 单流 `g1_nl` 从 `55.00/59.30` 推至 **`60.39–60.49 tok/s`**（20/20 EXACT） |
| **C-D15** | **全图 `<=3 KiB` SMEM 4-Cluster + `<=64 VGPR` 悬崖治理 + `0 B` LMEM 铁律收口**（Wave M3–M9 / M10-T1 / M10-V1） | 全仓 `__shfl_down_sync → __shfl_xor_sync`、GR `r2/r4` (`<*,false>` `63/64 VGPR, 2708/2724 B`) 切入 2-Cluster、`mtgpu "+R"` 约束、Wave M10-V1 `qsa_rope_sincos` `__forceinline__ float2` 清零 `imma_qsa_mixed_prep` `priv=24→0`（VGPR 同步大降 `93/91/94/92 → 75/67/90/88`） | 默认 ON（`wm10v_elf_audit.json`：`decode.cu.o` **324/324 核 `NONZERO_PRIV=0`**） | 消除全图 SMEM/VGPR/LMEM 隐式掉档，所有 324 枚 decode 核 `0 B` LMEM |
| **C-D16** | **QSA 令牌无关自适应切分 + 向量化 LDS + `hot_tail` TCO/`blk.40`/嵌套 hook 根治**（Wave M10-M1/M2 / N1 / Q2 / R4 / R4B / V3） | `attention_overhaul.hip` + `seams_cuda.cpp` + `saw4.hip` + `seams.cpp`：止损 `QSA_DIRECT_QGROUPS=1`（反 `CF-06`）；`ov_musa_qsa_calc_splits` 令牌数无关 `(<=64→1, <=1024→64, <=2048→16, >2048→128)` + `uint2`/`float4` LDS；排除 `blk.40` 热尾 + `saw4` 寄存器直编行 63 + `reset/load_state` 链表遍历 + `eval/window` 双卡 prep + `step4` 嵌套互斥；V3 翻 `QSA_SHARED_KV2=0` | `HERD_MUSA_QSA_DIRECT_QGROUPS=1`, `HERD_MUSA_QSA_SHARED_KV2=0`（默认） | `b2_288` 从 `76.42` 暴涨至 **`115.68`**，`b2_1280` 从 `47.63` 暴涨至 **`106.40`**，`b2_1280 s1@119` 彻底归零（**60/60 槽 100% BIT-EXACT**） |
| **C-D17** | **MoE Shared-First LPT + `SUBR2=1` + `wo r2 SK4` + `M_SUBS=2`/`M4_MIN=4096` + R3a**（Wave M10-O/P/R1a/R3a/T3/V2） | `imma_u4_experts.hip` + `imma_repack.hip` + `seams.cpp`：`dedup` `R=2` 压至 `<=64 VGPR`、`SUBR2=1` (`B=4/8` `+6.0%/+6.1%`)、Shared-First LPT + Shared 2-row 满波、`wo r2 64×512T SK4` (`41–43 VGPR`)、B=2 miss `state_` D2D 延迟过 `ev_dr`、`M_SUBS=2` (`wo n_out=2048` 64-CTA 2-Cluster) + U4/U8 同构 `HERD_MUSA_U4_DIRECT_M4_MIN=4096`（`wq/wqkv >=4096` 走 `M_SUBS=4`） | `HERD_MUSA_MOE_DEDUP_SUBR2=1`, `HERD_MUSA_U4_DIRECT_M4_MIN=4096`, `HERD_MUSA_DENSE_M2_MIN_N=2048`（默认） | `wm10v_final_default_ab.json`：`b4_mix` **`134.03`**、`b8_mix` **`173.38`**（Run2 `173.68`）、`b2_288` **`115.68`** |
| **C-D18** | **`blk.40` Whole-Draft U8 三剑客 + `--layer-split 22` 双卡再均衡**（Wave M10-S2） | `imma_repack.{hpp,hip}` + `seams.cpp`：S2A `wo` U8 `64×512T SK4` 内联 `mulsig`；S2B U8 Shared Expert `4/6→2` 满波 2-KiB-SMEM 核；S2C `q4_mtp_eh_concat + fast_quant(4096)` 延迟单核融合（消 128 KiB `gr_xn_` 往返）；实证 `--layer-split 22` 全面优于 `21`/`23` | 默认 ON（`--layer-split 22` 推荐） | `wm10s2s4:Arm7` + `wm10v`：`g1` 推至 **`55.58–60.39 tok/s`**，`b2_288` **`115.68`**，`b2_1280` **`106.40 tok/s`**（20/20 EXACT） |
| **C-D19** | **DFlash-2 `attn_mix` Tap 修复 + `seams` 同步/生命周期闭环 + 全 SFU 核瘦身**（Wave X49–X55，`375f9e7`） | `seams.cpp` + `musa_fast_dflash2.hip`：① tap 特征源从 `layer_tail(il)` 的 `hc_mean(r_)` 修正为 `layer_head(il+1)` `hc_attn` 混合输出 `xn_`（覆盖双卡跨卡 `g0_taps` 与单卡，`HERD_MUSA_DF2_TAP_MODE=attn_mix` 默认 ON）；② `musa_df2_maybe_capture_attn_tap` `noexcept` fail-closed、`stage_landing_to_ring` 异步 D2H 后同步、`on_eval_done` `n>kMaxRows` 按 `g0/g1` ring dirty 门控、burst 末拍与 `drain_slot` 刷盘、`musa_df2_route_for` 禁 `bound_==0` 盗槽、`solo→BGEN` 增量回放防毒化；③ `select` / `gqa_attn` / `splitk` 全切单指令 SFU、`ingest` 融合 `rms_norm_quant`、4 B fp16/u16 `U8_G32` 元数据与无 UB 钳位（`G32`/`GRAPH`/`DF2_DUAL` 仍默认 OFF，见 `O-24`） | `HERD_MUSA_DF2_TAP_MODE=attn_mix`（默认 ON，仅挂载 `--dflash2` / `HERD_MUSA_DFLASH2_DIR` 时生效） | `x49`/`x50`/`x55_ab` 真机实证：Bug #1 接受率跃升 **`+13.5..+34.9 pp`**（`code 90.48 / math 80.45 / doc288 66.96 t/s` 单流 `per-row 6.311 ms`）；`B4 solo→BGEN` 零毒化（`SOLO 69.5% → DUAL 78.4%/82.4%`）；本地 12 套 DF2 单测 **68/68 OK**、`verify_modules.py` **21/21 PASS** |

#### 2× MTT S80 吞吐演进对照（`c3cfb6e` 基线 → Wave M10-V 开箱 0-extra-env 终局实测，`wm10v_final_default_ab.json`）

| 场景 Case（`n_new=128`） | 原基线 `c3cfb6e` (`sp21`) | Wave M10-V NoDraft (`sp22`, 0 env) | Wave M10-V MTP Run1 (`sp22`, 0 env) | Wave M10-V MTP Run2 (`sp22`, 0 env) | Wave M10-V MTP 均值 | MTP vs 同版 NoDraft | 相对 `c3cfb6e` 跃迁 | Exact（vs `R0_sp22`） |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `g1_nl` (`B=1`) | 55.00–59.30 | 55.19 | **60.49** | 60.29 | **60.39** | +9.42% | +1.8% ~ +9.8% | 3/3 EXACT |
| `g1_doc288a` (`B=1`) | — | 53.91 | **58.59** | 58.53 | **58.56** | +8.63% | — | 3/3 EXACT |
| `g1_doc288` (`B=1`) | — | 55.16 | **59.11** | 58.88 | **59.00** | +6.95% | — | 3/3 EXACT |
| `g1_doc1024` (`B=1`) | — | 51.77 | **55.67** | 55.49 | **55.58** | +7.36% | — | 3/3 EXACT |
| **`b2_288` (`B=2`, 优先)** | ~90 | 100.02 | 115.64 | **115.72** | **115.68** | **+15.66%** | **+28.5%** | **6/6 EXACT** |
| **`b2_1280` (`B=2`, 优先)** | — | 93.29 | 106.31 | **106.48** | **106.40** | **+14.05%** | — | **6/6 EXACT** |
| `b4_mix` (`B=4`) | 81.72 (ND) | 133.14 | **134.06** | 133.99 | **134.03** | +0.66% | **+64.0%** | **12/12 EXACT** |
| `b8_mix` (`B=8`) | 88.89 (ND) | 170.29 | 173.09 | **173.68** | **173.38** | +1.82% | **+95.1%** | **24/24 EXACT** |

---

### 6.4 CLOSED — FALSIFIED 表（`CF-01` ~ `CF-06`：仅收录具备显式、零 `sorry`、可追溯第一性原理证明的窄命题）

> **审核标准**：每条必须显式写出 **(1) 第一性原理公理/事实、(2) 零 `sorry` 严格证明、(3) 精确关闭边界（不越界封杀变种）**。未达到此标准的历史负结果（含 `S1` 解耦、`S3` `r64`、`T2` `111-VGPR window2`、`Q3` `GDN_VSPLIT_WO`、`O-12` `HC U4`、`U3_main`、`B2_WLEN3`、`BLK40_U4`、`INLINE_ROUTE`、`SEQS4`、`WO_R4_SK4`、`Q1` `GR_PACK_INJ`）均严格保留于 **§6.2 OPEN 表**。

#### `CF-01`：无全 Grid 并发驻留契约下的阻塞式全 Grid 跨 CTA 屏障必存在死锁
- **第一性原理公理**：Coffman 死锁四条件（互斥执行槽、不可抢占 CTA 执行期、持有槽位并等待、循环等待）；硬件/驱动公理：`mp_21` 上 `musaLaunchCooperativeKernel` 返回 `801 (operation not supported)`，普通 launch 不保证 $G$ 个 CTA 同时驻留于执行槽（调度偏斜下允许将 $\ge 2$ 个 CTA 串行排队到同一 MP/执行槽）。
- **严格证明（反例构造，0 `sorry`）**：
  设核内存在阻塞式全 Grid 屏障 `barrier(G)`，满足：$\forall b \in \{0,\dots,G-1\}$，CTA $b$ 只有在观测到全部 $G$ 个 CTA 均到达后才执行 `END` 释放其 MP 执行槽。取任意一次普通发射中，调度器已将 $k < G$ 个 CTA 装满活跃执行槽（设为集合 $A$），剩余 $G - k \ge 1$ 个 CTA（设为集合 $Q$）在 CDM/PDS 队列中等待 $A$ 中至少一个 CTA 退出并释放槽位。则：
  1. $\forall a \in A$，因 $Q \neq \emptyset$ 尚未上线到达屏障，$a$ 永不退出释放槽位（持有并等待）；
  2. $\forall q \in Q$，因活跃槽满且执行中 CTA 不可让出槽位（非合作抢占），$q$ 永不上线到达屏障；
  构成严格依赖环 $A \xrightarrow{\text{等到达}} Q \xrightarrow{\text{等槽位}} A$。因此在无外部超时强制退出下，程序必死锁（实机普通发射 `32×512T` 已验证触发 GPU0 CDM 永久挂死）。$\blacksquare$
- **严格边界（不关闭什么）**：仅关闭“无并发驻留契约下的阻塞式全 Grid 跨 CTA 屏障”；**绝不关闭** `MUSA_EXECUTE_COUNT=1` 确定性驻留探测、无全 Grid 屏障的 Work-Stealing 持久核或单向无环同步（见 **`O-14` / `O-16`**）。

#### `CF-02`：同卡片上 SLC 一致性场景下，`__threadfence()` 被 `__musa_barrier_slc()` 严格支配
- **第一性原理公理**：硬件内存层级包含偏序 $\text{L1} \subset \text{SLC} \subset \text{EXT}$（外部 GDDR6/PCIe）；`mp_21` 目标码实证反汇编（`probe.bc → llc`）：`__musa_barrier_slc()` 生成单条 SLC 域指令 `f6fc8195`（56B），`__threadfence()` 生成 `EXT` 域指令 `f6fcc195` + 全刷指令 `b6fcc495`（68B）。
- **严格证明（指令动作集真包含，0 `sorry`）**：
  对于仅需同卡多个 MP 之间建立全局内存可见性的同步点，所有 MP 共享片上一致点 SLC，故语义充分条件是“写操作落入 SLC 且可见”（动作集 $A(\text{SLC})$）。而 `__threadfence()` 执行的硬件刷新域为 `EXT`，其完成必先使数据穿过 SLC 再刷至外部总线域，即硬件刷洗与停顿事件满足真包含 $A(\text{SLC}) \subsetneq A(\text{EXT})$。由单调性知在任意工作负载下其硬件代价满足 $T(\text{EXT}) \ge T(\text{SLC})$，且额外刷出 SLC 至 EXT 会引入严格多余的外部总线等待（实机 4-CTA 实测 $19.01\ \mu\text{s}$ vs $3.92\ \mu\text{s}$）。故在同卡同步语义下 `__threadfence()` 被 `__musa_barrier_slc()` 严格支配。$\blacksquare$
- **严格边界（不关闭什么）**：仅关闭“同卡 SLC 一致性场景下使用 `__threadfence()`”；**绝不关闭**跨卡 P2P/Host 可见同步（需 `EXT`/system 域），也**绝不关闭**寻找比 `__musa_barrier_slc()` 更轻量的同步原语（见 **`O-04` / `O-18`**）。

#### `CF-03`：Qwen4 Hyper-Connection 中将非平凡 SmoothQuant 缩放直接折叠进共享 `RMSNorm.weight` 在代数上不可行
- **第一性原理公理**：函数恒等性定义；Qwen4 HC 算子图结构：`gr_xn` $= \operatorname{RMSNorm}(r) \odot w_{\text{norm}} \in \mathbb{R}^{4\times d}$ 同时流入下游分支 1（线性投影 $y_1 = W_{\text{down}} \cdot \text{gr\_xn}$）和分支 2（门控聚合 $y_2 = \sum_{c=0}^{3} g_c \cdot \text{gr\_xn}_c$，其中 $g_c \in \mathbb{R}$ 为标量门、无通道矩阵乘法）。
- **严格证明（代数不等价，0 `sorry`）**：
  设 SmoothQuant 通道缩放矩阵为对角阵 $S = \operatorname{diag}(s_1,\dots,s_d)$ 且非平凡（$\exists i,\ s_i \neq 1$）。若将 $S^{-1}$ 吸收进共享 `w_norm` 得 $w'_{\text{norm}} = S^{-1} w_{\text{norm}}$、$W'_{\text{down}} = W_{\text{down}} S$，则：
  1. 分支 1：$y'_1 = (W_{\text{down}} S)(S^{-1} \text{gr\_xn}) = W_{\text{down}} \cdot \text{gr\_xn} = y_1$（恒等）；
  2. 分支 2：$y'_{2,i} = \sum_{c=0}^{3} g_c (s_i^{-1} \text{gr\_xn}_{c,i}) = s_i^{-1} \sum_{c=0}^{3} g_c \text{gr\_xn}_{c,i} = s_i^{-1} y_{2,i}$。
  对任意非零输入使得 $y_{2,i} \neq 0$，由 $s_i \neq 1 \implies s_i^{-1} \neq 1$ 必得 $y'_{2,i} \neq y_{2,i}$，即精确算术下 $y'_2 \not\equiv y_2$，误差下界为 $|s_i^{-1} - 1| \cdot |y_{2,i}| > 0$（实机曾观测到 29.9% 输出误差）。因此该折叠变换在代数上不可能等价。$\blacksquare$
- **严格边界（不关闭什么）**：仅关闭“把 $S^{-1}$ 折叠进共享 `w_norm`”；**绝不关闭**将 $S^{-1}$ 存为独立尾表 `smooth_off`、仅在 `gr_down` 量化前局部乘入从而保持 `gr_xn` 逐位不变的实现（见 **`O-12`**）。

#### `CF-04`：网格规模 $G < N_{\text{MP}}$ 的核心物理空转定理与 Little's Law 带宽上界
- **第一性原理公理**：鸽巢原理；Little's Law（稳态吞吐 $=$ 在途工作量 $/$ 往返延迟）；GPU 执行模型公理：单个 CTA 在执行期间严格绑定到 1 个 MP；MTT S80 硬件常数 $N_{\text{MP}} = 32$，每 MP 在途访存容量受物理寄存器与 MSHR 上限 $I_{\text{MP}}$ 约束，访存往返延迟为 $L_{\text{DRAM}}$。
- **严格证明（计数与 Little's Law 上界，0 `sorry`）**：
  设某核发射总网格数为 $G$（$1 \le G < N_{\text{MP}}$），令 $c_m \in \mathbb{Z}_{\ge 0}$ 表示分配到第 $m$ 个 MP 的 CTA 数，则 $\sum_{m=1}^{N_{\text{MP}}} c_m = G$。记非空 MP 集合 $M_+ = \{m \mid c_m \ge 1\}$，有 $|M_+| \le \sum_{m \in M_+} c_m = G$，故：
  1. **严格算力/端口闲置下界**：物理闲置 MP 数 $N_{\text{idle}} = N_{\text{MP}} - |M_+| \ge N_{\text{MP}} - G > 0$，全芯片峰值算力与发射端口利用率严格受上界 $\frac{G}{N_{\text{MP}}}$ 约束（例如 `W=2` `MOE_ZERO_BAR_FUSED` 中 $G=18 \implies N_{\text{idle}} \ge 14$，至少 $43.75\%$ MP 物理空转）；
  2. **Little's Law 访存带宽上界**：全芯片最大在途显存字节为 $|M_+| \cdot I_{\text{MP}} \le G \cdot I_{\text{MP}}$，故稳态访存带宽严格受限于
     $$\text{BW}(G) \le \min\!\left(\frac{G \cdot I_{\text{MP}}}{L_{\text{DRAM}}},\ \text{BW}_{\text{GDDR}}\right)$$
     因此，当且仅当 $G < G_{\text{crit}} \triangleq \frac{\text{BW}_{\text{GDDR}} \cdot L_{\text{DRAM}}}{I_{\text{MP}}}$（且在无 L2 的 $N_{\text{MP}}=32$ 芯片上，$G \ll 32$ 必然触发该下界）时，该网格配置在物理上严格不可能打满 $\text{BW}_{\text{GDDR}}$。$\blacksquare$
- **严格边界（不关闭什么）**：仅关闭“算力受限下 $G < 32$ 的核心空转”及“无 L2 访存受限下 $G < G_{\text{crit}}$ 的欠饱和发射配置本身”；**绝不关闭**将同一融合算子改写为 Split-K / Split-N / 更高 batch 使 $G \ge \max(32, G_{\text{crit}})$（最好 $G \ge 64$ 且对齐 32 的倍数）的高并发变种（见 **`O-20`**）。

### Wave CDM-7A（2 流特化 `R=2` GR + `mixed_prequant<2>` 默认开启，2026-12-12 实机全套验证）
- **改动**：
  1. `features/grouped-moe/src/imma_repack.hip`：为 `imma_gr_down_prequant_rN_kernel`、`imma_gr_up_gate_mean_128cta_rN_kernel` 与 `exec_c64_fw256_tile_2048_prequant_rN` / `imma_mixed{2..5}_u4u8_prequant_rN_kernel` 补齐原生 **`R=2`** 特化（`kStride=256, kPasses=2`，同步减半、DP4A 算力减半，避免 `rows==2` 借用 `R=4` 做 2 倍空转）。
  2. `features/grouped-moe/src/seams.cpp`：`HERD_MUSA_MIXED_PREQ_MIN_ROWS` 默认值 `3 -> 2`，`rows==2` 全面消除每拍数千次冗余内联 FP32 量化。
- **MTGPU ELF 审计（`decode.cu.o`, `mp_21`）**：
  - `imma_gr_down_prequant_rN_kernel<2, U4/U8>`：`37 / 34 VGPR, priv=0, sm=2836 B, atom=0`（4-CTA/MP）。
  - `imma_gr_up_gate_mean_128cta_rN_kernel<2, ...>`：`20–25 VGPR, priv=0, sm=1060 B, atom=0`（4-CTA/MP）。
  - `imma_mixed{2..5}_u4u8_prequant_rN_kernel<2>`：`40 VGPR, priv=0, sm=2580 B, atom=0`（4-CTA/MP）。
- **实机双卡 `2× MTT S80` 全套验证（md5 `bf744938f5b311e4fb489426ed4bb084`, `env={}`, `rc=0`, P2P 洁净 `{0:[14196,16335], 1:[14196,16335]}`）**：
  - `g1_nl = 59.14 tok/s`（vs CDM-6C `58.41`, `+0.73`）；`g1_doc288 = 58.97`；`g1_doc1024 = 56.79`。
  - **`b2_288 = 122.38 tok/s`**（`prof` 臂 `122.97`，vs CDM-6C `118.31`, **`+4.07..+4.66 tok/s`**）。
  - **`b2_1280 = 125.39 tok/s`**（`prof` 臂 `126.65`，vs CDM-6C `121.28`, **`+4.11..+5.37 tok/s`**）。
  - **`b4_mix = 164.68 tok/s`**（`4/4` 0-ULP exact，vs CDM-6C `163.57`, `+1.11`）。
  - **`b8_mix = 231.38 tok/s`**（`8/8` 0-ULP exact，vs CDM-6C `231.07`, `+0.31`）。
  - `VERDICT cdm7a_default 12 20`。
- **对照验证（保持关闭）**：
  - `HERD_MUSA_MOE_R2_LAYOUT=both + HERD_MUSA_GR_FAST_MIN_ROWS=1` 在 `b2_288/b2_1280` 略降（`122.10 / 125.00`），保持默认 `gu` 与 `MIN_ROWS=2`。
  - `HERD_MUSA_GDN_VSPLIT_WO=4` 在 `b2_288` 冲上 `127.45 tok/s`（证明 128-CTA Split-V GDN 存在显著带宽红利），但因走旧 `wo` 核且有 token-0 FP 漂移导致 `g1_nl=56.71 / b2_1280=121.10`，不默认开启，指导 Wave CDM-7B 实现 0-ULP 无原子 128-CTA Split-V + 融合 `norm_sigmoid_quant` + 新 128-CTA `wo`。

### Wave CDM-8C (DEFAULT-ON, S80 Verified `378b591b`)
- **256-CTA Full-Occupancy `wo` (`imma_u4_c64_prequant_256cta_rN_kernel<2/4/8>`)**: `features/grouped-moe/src/imma_u4_experts.hip`. Replaces the 50%-idle `128cta<8>` (`k_p=2` left `k_sub=2,3` idle) and old `64-CTA` inline-FP32 `wo` (`rows in 2..4`) with `blocks8 = n_pad >> 3` (`256 CTAs = 2 CTA/MP`, 100% thread utilization across `R=2/4/8`, 2 accumulators/thread -> `28/34/34 VGPR, priv=0, sm=2580 B, atom=0`). Default-ON via `HERD_MUSA_DENSE_256CTA=1` and `HERD_MUSA_WO_PREQ_MIN_ROWS=2`; `HERD_MUSA_MOE_DOWN_PREQUANT` scoped default-ON to `R >= 4`.
- **S80 0-extra-env verification (`cdm8c_default`, `378b591b07317a11e95fa14c8967d38e`, `rc=0`, `p2p_after == p2p_before`, `VERDICT 12 20`)**:
  - `g1_nl = 59.38`, `g1_doc288a = 60.43`, `g1_doc1024 = 58.81`
  - `b2_288 = 122.95 tok/s`, `b2_1280 = 126.40 tok/s`
  - **`b4_mix = 171.60 tok/s`** (`4/4` 0-ULP exact; `+4.07` vs CDM-8A, `+24.28` vs CDM-4, `+38.46` vs `wm10v`)
  - **`b8_mix = 239.81 tok/s`** (`8/8` 0-ULP exact; `+2.44` vs CDM-8A, `+43.59` vs CDM-4, `+69.52` vs `wm10v`; peak `239.91`)
- **Ruled out on S80**: `HERD_MUSA_QSA_256T=1` (`0/20`, regressed across all suites), standalone 1-CTA `imma_u4_compact_experts_kernel` (`-4.0..-4.5 ms/beat` from 40 extra full-GPU drains; kept opt-in `=1` only), and `HERD_MUSA_GDN_VSPLIT_WO=4` (`100 VGPR` 1-CTA/MP, slower on `b2`).

### Wave CDM-8A（MoE DOWN 16× 预量化消除 + 2 流 128-CTA QSA `wo`，2026-12-12 实机全套验证）
- **改动**：
  1. `features/grouped-moe/src/imma_u4_experts.hip`：新增 `imma_u4_quant_h512_batch_kernel`（1 CTA/row × 256T，复用 `u4_quant_h512_256t` 保证 0-ULP 位等价，预分配 64 KiB/卡暂存区避免图捕获期分配），并在 `imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel`（`R=4/8`）与 `imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2>`（`R=2`）中新增 `PREQUANT_H=true` 路径（`HERD_MUSA_MOE_DOWN_PREQUANT` 默认开启）。消除全部 16 个 DOWN CTA/expert 的 16× 冗余 FP32 `h_buf` 读取（`80 MB/beat -> 20 MB/beat` SLC-hot）与 16× 冗余量化（每拍消除 43,520 次量化、每 CTA 屏障从 8 次降至 1 次）。
  2. `features/grouped-moe/src/imma_u4_experts.hip`：`HERD_MUSA_MULSIG_128CTA` 默认开启 `rows==2`（接入 128-CTA `wo`，`b2` 提速且保持 `b4`/`b8` 0-ULP exact）。
  3. `features/leapquant-v3/src/gdn_leap.hip`：修复 `leap_q4_gdn_fp16_splitv_scaled_musa_kernel` 中 `s_k + k_off0 + 32` 索引缺陷为 `s_k + k_off1`，并新增 `imma_quant_compact_gdn_scale_4096_kernel`（`36 VGPR, priv=0, sm=596 B, atom=0`）接入 128-CTA `wo`（`HERD_MUSA_GDN_VSPLIT_WO=4` 实测 `g1_doc288=61.87`, `b2_1280=128.40`）。
- **MTGPU ELF 审计（`decode.cu.o`, `mp_21`）**：
  - `imma_u4_quant_h512_batch_kernel`：`21 VGPR, priv=0, sm=1108 B, atom=0`（4-CTA/MP）。
  - `imma_u4_moe_decode_down_fw256_dedup_rN<2, ..., PREQUANT_H=true>`：`38–40 VGPR, priv=0, sm=1624 B, atom=0`（4-CTA/MP）。
  - `imma_u4_moe_decode_down_fw256_dedup_subr2_rN<4/8, ..., SERIAL_TILE=true, PREQUANT_H=true>`：`53–60 VGPR, priv=0, sm=1704–1832 B, atom=0`（4-CTA/MP）。
- **实机双卡 `2× MTT S80` 全套验证（md5 `5db37d1265a3706b18f7c80b13dfe14f`, `env={}`, `rc=0`, P2P 洁净 `{0:[14196,16335], 1:[14196,16335]}`）**：
  - `g1_nl = 59.16 tok/s`, `g1_doc288a = 58.72`, `g1_doc1024 = 58.51`。
  - **`b2_288 = 123.14 tok/s`**（vs CDM-7A `122.38`, `+0.76`; vs CDM-4 `110.54`, `+12.60`; vs `wm10v` `100.02`, **`+23.12`**）。
  - **`b2_1280 = 126.48 tok/s`**（vs CDM-7A `125.39`, `+1.09`; vs CDM-4 `114.56`, `+11.92`; vs `wm10v` `93.29`, **`+33.19`**）。
  - **`b4_mix = 167.53 tok/s`**（`4/4` 0-ULP exact，vs CDM-7A `164.68`, **`+2.85`**; vs CDM-4 `147.32`, **`+20.21`**; vs `wm10v` `133.14`, **`+34.39`**）。
  - **`b8_mix = 237.37 tok/s`**（`8/8` 0-ULP exact，vs CDM-7A `231.38`, **`+5.99`**; vs CDM-4 `196.22`, **`+41.15`**; vs `wm10v` `170.29`, **`+67.08`**）。
  - `VERDICT cdm8a_default 12 20`。

#### `CF-05`：无超线性缓存跃迁假设下，小矩阵逐层同步双卡列切分 TP=2 的通信-计算下界不等式
- **第一性原理公理**：物理传输下界（数据量 / 通道峰值带宽）与串行关键路径可加性；无 NVLink 双卡 P2P 同步单次延迟下界 $L_{\text{P2P}} > 0$；前置条件（无超线性缓存跃迁）：设单卡读取该矩阵的有效带宽为 $\text{BW}_1$，双卡列切分后每卡读取 $M/2$ 字节的有效带宽为 $\text{BW}_2$，且满足 $\text{BW}_2 \le \text{BW}_1$（冷读 GDDR6 矩阵成立）。
- **严格证明（时间下界不等式，0 `sorry`）**：
  考虑读取总字节数为 $M$ 的矩阵并在输出端产生 $S_{\text{act}}$ 字节同步激活的单次线性投影：
  1. 单卡执行时间：$T_1 = \frac{M}{\text{BW}_1} + T_{\text{fixed}}$；
  2. 双卡列切分 TP=2 且输出须立即跨卡汇合给下游时，通信与同步位于关键路径上：
     $$T_2 \ge \frac{M/2}{\text{BW}_2} + L_{\text{P2P}} + \frac{S_{\text{act}}}{\text{BW}_{\text{PCIe}}} + T_{\text{fixed}}$$
  在 $\text{BW}_2 \le \text{BW}_1$ 条件下，有 $\frac{M/2}{\text{BW}_2} \ge \frac{M}{2 \cdot \text{BW}_1}$，故 $T_2 < T_1$ 的**严格必要条件**为：
  $$\frac{M}{2 \cdot \text{BW}_1} > L_{\text{P2P}} + \frac{S_{\text{act}}}{\text{BW}_{\text{PCIe}}} \iff M > M_{\text{crit}} \triangleq 2 \cdot \text{BW}_1 \cdot \left(L_{\text{P2P}} + \frac{S_{\text{act}}}{\text{BW}_{\text{PCIe}}}\right)$$
  反之，对任意满足 $M \le M_{\text{crit}}$ 且 $\text{BW}_2 \le \text{BW}_1$ 的逐层同步投影，必有 $T_2 \ge T_1$（严格不可能净提速）。代入 $\text{BW}_1 \approx 407.75\text{ GB/s}$ 及保守下界 $L_{\text{P2P}} \ge 10\ \mu\text{s}$，得 $M_{\text{crit}} \gtrsim 8.15\text{ MB}$，故每层 $0.5\text{–}4\text{ MB}$ 冷读 dense 矩阵的逐层同步 TP=2 必然净负。$\blacksquare$
- **严格边界（不关闭什么）**：仅关闭“同时满足 $\text{BW}_2 \le \text{BW}_1$、$M \le M_{\text{crit}}$ 且须逐层同步的 TP=2”；**绝不关闭**① $M \gg M_{\text{crit}}$ 且 $S_{\text{act}}$ 极小的超大矩阵双卡切分（已交付 **`C-D14`**：199 MB `lm_head` 双卡各算一半、仅传 8B argmax），② 热重用矩阵分片后跨入每卡 2 MB SLC 容量悬崖导致超线性带宽跃迁（$\text{BW}_2 > \text{BW}_1$）的特例，③ 异步流水隐藏通信（对称 PP=2 Tik-Tok，见 `C-D01`）。

#### `CF-06`：`mp_21` (`L2=0`) 无 SLC 跨 CTA 驻留保证下，GQA 同 KV-head 拆分为 $k$ 个独立 Q-group CTA 的冷读流量放大定理
- **第一性原理公理**：数据守恒与物理带宽下界；硬件公理：`mp_21` `L2 = 0`，单 MP L1 缓存不跨 CTA 共享，不同 CTA 之间无片上数据转发通道；前置条件（无跨 CTA SLC 驻留命中）：单 KV-head 需扫描的冷 KV 总字节数为 $B_{\text{KV}}$，在长上下文或 `CsFence + InvCache` 之后其工作集不在跨 CTA 共享缓存中命中（或需独立从 GDDR6 读入）。
- **严格证明（流量与时间下界，0 `sorry`）**：
  设一个 GQA KV-head 对应 $g$ 个 query head（Qwen4 中 $g = 8$），将其划分为 $k \ge 2$ 个互不相交的非空 Q-group，并分配给 $k$ 个独立 CTA 分别计算各自 Q-group 对同一段长度 $L$ 的 KV 的注意力得分与加权和。由于每个 CTA $i \in \{1,\dots,k\}$ 的输出均依赖于全部 $L$ 条 KV 记录且 CTA 间无共享 L1/L2：
  1. 在无跨 CTA SLC 命中假设下，每个 CTA 必须至少完整读取该 KV-head 全部 $B_{\text{KV}}$ 字节一次，故芯片对 GDDR6 发出的总 KV 读流量满足下界：
     $$V_{\text{KV}}(k) = \sum_{i=1}^{k} B_{\text{KV}} = k \cdot B_{\text{KV}} = k \cdot V_{\text{KV}}(1)$$
  2. 设该核内存带宽受限于峰值 $\text{BW}_{\text{GDDR}}$，则单凭 KV 读流量决定的执行时间下界为：
     $$T_{\text{KV}}(k) \ge \frac{k \cdot B_{\text{KV}}}{\text{BW}_{\text{GDDR}}} = k \cdot T_{\text{KV,min}}(1)$$
  因此在带宽受限且已满足并发饱和（$G(1) \ge G_{\text{crit}}$）的上下文区间，跨 CTA 拆分 $k$ 个 Q-group 必然引起 $k\times$ 物理 KV 带宽放大与同步 $k\times$ 内存下界恶化（实机 `wm10_sprint.json` vs `wm10_qg1_sprint.json` 验证 `QGROUPS=4` 在 `b2_1280` 跌至 `47.63` vs `QG=1` `88.53–106.40 tok/s`，退化高达 `-46%`）。$\blacksquare$
- **严格边界（不关闭什么）**：仅关闭“在 `L2=0` 且已满足并发饱和的冷读区间，跨独立 CTA 拆分同一 KV-head 的 Q-group（`QGROUPS=k`）”；**绝不关闭**① 极短上下文 $G(1) \ll 32$ 且 KV 完全常驻 2 MB SLC（违反冷读前提）的特例，② **单 CTA 内共享读一次 KV、同时服务多 Q-group 或多 token 行**的核内共享方案（只要 VGPR 不跨悬崖，见 `O-21`）。

---

### 6.5 推进顺序与验收边界

1. **多行稳定性**：以 4f8de896 的完整 128-token 工程对照为起点。保留工作分支，出现退步就分离影响因素，不因一个失败特例关闭路线。
   - 每臂单独比对所有槽的完整 token、退出状态和双卡回收。不同请求顺序要分开报告。 `BGEN` 每槽先发 T、DONE 1、BADM，再发 BT/BDONE。以各槽的首个 T 计时到末个 BT，不能从最后一条 BADM 开始冒充全 511 间隔。
2. **O-05**：用生产权重、真实路由、单流和并发看整个计算段，不能用独立 DOWN 的时差乘以层数宣称已提速。
3. **CDM 混合路线**：先验证「真实图分段 → 多 CTA 合核/预取 → 有序消费」，再测跨步控制。
   - 比较对象是当前的 mixed 投影与延迟 combine，不是已经不存在的串行小核。条件图的应用要同时检验停止、拒绝及跨步状态推进。
4. **长上下文 QSA**：冷段 DP4A 是显式量化变种，不能与基准精度混报。
   - `HERD_MUSA_QSA_COLD_DP4A=1` 的两轮全词表 teacher-forced 均**未过**：int8 查询 mean KL `0.01629`，双字节高/低查询 `0.01560`（门槛 0.01），后者的 max KL `0.05477`、top-1 `22/24`。不要再把它写成待补质量门的候选；若继续，必须先改量化/误差界，仍不得默认开启。
   - O3 的 `window2_hot`/`window_hot` 实测仍为 96–104 VGPR，未达到 64；保留实测结论，不以源码形状代替 ELF。


---

## 7. 工程移交快照（2026-12-13，Wave CDM-8C → 新模型切换 & Wave CDM-9）

本节记录截至 **2026-12-13** 的完整双机现状、已验证基线、实测排雷清单、待切换社区新版模型信息与下一阶段（Wave CDM-9）最优先推进路线，供后续接手人员无缝续跑。

### 7.1 当前双机与代码仓状态（全实机核验）

- **开发机 (`JYSZ`)**：`~/PolyStrataHerd`
  - `third_party/upstream`：`0` 脏行（严守红线 1）。
  - 本阶段同步修改的核心文件（已与 S80 完全同步）：
    - `features/grouped-moe/src/imma_repack.hip`（Wave CDM-6A/6B/6C/7A）
    - `features/grouped-moe/src/imma_u4_experts.hip`（Wave CDM-6C/7B/8A/8C）
    - `features/grouped-moe/src/imma_u4_experts.hpp`
    - `features/grouped-moe/src/seams.cpp`
    - `features/leapquant-v3/src/gdn_leap.hip`（Wave CDM-7B `k_off1` 修复 + Split-V 门控模板）
    - `features/leapquant-v3/src/seams_qwen4.cpp`
- **S80 实测机 (`kunweiz@172.24.14.181`，`e5-2698b`，`2× MTT S80 mp_21`，Driver `5.2.0-server`)**：
  - 当前已编译并验收的二进制：`/home/kunweiz/PolyStrataHerd/build/musa-mp21/upstream/strata-poly`
  - **MD5**：`378b591b07317a11e95fa14c8967d38e`（Wave CDM-8C 默认开启版）
  - **编译命令**：
    ```bash
    cd ~/PolyStrataHerd
    LD_LIBRARY_PATH=/home/kunweiz/.cache/herd_tmp_bak/herd_musa_xml2:/usr/local/musa/lib       cmake --build build/musa-mp21 --target strata-poly -j$(nproc)
    ```
  - **验收脚本**：`/home/kunweiz/.cache/herd_tmp_bak/wave-remote3/arms.py`（`arms.run(name, env, mask="1248")`）。
  - **双卡状态**：干净无残留进程，P2P 正常 `{0: [14196, 16335], 1: [14196, 16335]}`；`/home` 磁盘剩余 **43 GiB**（`111G` 总，`63G` 已用）。

### 7.2 当前默认开启基线成绩（Wave CDM-8C，`378b591b`，零额外环境变量）

目标模型：`Qwen4-35B-A3B-UD-IQ2_M-merged.gguf`，`--layer-split 22 --kv q8_0 --max-context 4096 --batch 8 --lookup 0 --batch-mtp`，`HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft`，`HERD_LEAP=1`，`HERD_TQ_KV=saw4k4v`。

| 套件 | `wm10v` 历史参考 | Wave CDM-4 | Wave CDM-8A (`5db37d12`) | **Wave CDM-8C (`378b591b`, 当前默认)** | 较 CDM-4 / `wm10v` 净增 | 精度校验 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `g1_nl` | 55.19 | 56.48 | 59.16 | **59.38 tok/s** | `+2.90 / +4.19` | 正常 |
| `g1_doc288a` | — | — | 58.72 | **60.43 tok/s** | — | 正常 |
| `g1_doc1024` | — | — | 58.51 | **58.81 tok/s** | — | 正常 |
| `b2_288` | 100.02 | 110.54 | 123.14 | **122.95 tok/s** | **`+12.41 / +22.93`** | 正常 |
| `b2_1280` | 93.29 | 114.56 | 126.48 | **126.40 tok/s** | **`+11.84 / +33.11`** | 正常 |
| `b4_mix` | 133.14 | 147.32 | 167.53 | **171.60 tok/s** | **`+24.28 / +38.46`** | **`4/4` 0-ULP 精确** |
| `b8_mix` | 170.29 | 196.22 | 237.37 | **239.81 tok/s**（峰 `239.91`） | **`+43.59 / +69.52`** | **`8/8` 0-ULP 精确** |

- **Wave CDM-8C 关键默认开关**：
  - `HERD_MUSA_DENSE_256CTA`（默认 ON）：`imma_u4_c64_prequant_256cta_rN_kernel<2/4/8>`（`28/34/34 VGPR, priv=0, sm=2580 B, atom=0`，256 CTAs = 2 CTA/MP，100% 线程满载）。
  - `HERD_MUSA_WO_PREQ_MIN_ROWS`（默认 `2`）：让 2/4/8 流全部 40 层 `wo` 统一走 256-CTA 预量化路径（较旧 64-CTA 内联 FP32 路径在 `b4_mix` 上单步提速 `+4.07 tok/s`）。
  - `HERD_MUSA_MOE_DOWN_PREQUANT`（默认 ON，作用域收窄至 `R >= 4`；`R=2` 仅在显式设为 `=2` 时启用）。
  - `HERD_MUSA_MOE_COMPACT`（默认 OFF，仅 `=1` opt-in；独立 1-CTA 压缩核已被证伪）。

### 7.3 新版社区模型切换状态（2026-12-13 已完成下载与切换）

- **HuggingFace 仓库**：`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`
- **远端已落盘路径（`172.24.14.181`）**：`/home/kunweiz/models/Swift-Qwen4-35B-A3B-UD-Q4_K_XL/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00001-of-00002.gguf`（及 `00002-of-00002.gguf`，由 `strata-poly` 原生直接加载两分片，无需 merge 副本）。
- **装载与切层实测**：固定 **`--layer-split 22`** 为全局最优（`split=21/23` 均已实机证伪劣于 22）；全 41 层（40 主层 + `blk.40`）全部路由专家 `10,496/10,496` 装入 Contig64 U4 常驻双卡 VRAM（`0 U3_g256 + 22 U4` on GPU0 `8,581 MiB`、余 `3,353 MiB`；`0 U3_g256 + 19 U4` on GPU1 `7,411 MiB`、余 `4,124 MiB`）；`output.weight` `[2048, 248320]`（原 `Q6_K`）重排为 U3_g256（`198.66 MB`），草稿词表 `dr=131,072`（`104.86 MB`）。
- **远端验收脚本与基线**：`/home/kunweiz/.cache/herd_tmp_bak/wave-remote3/arms_q4kxl.py`（基线 `q4kxl_bmtp_qsa128.json` / `q4kxl_prof_qsa128.err`；NoDraft 参照 `q4kxl_nodraft_golden.json`）。

### 7.4 已实测证伪的路线（请勿重复踩坑）

1. **`HERD_MUSA_QSA_256T=1`**（旧 256T，`cdm8b_probe_qsa256`）：全线倒退且 `VERDICT 0/20`，**已彻底删除死代码**。
2. **独立 1-CTA `imma_u4_compact_experts_kernel`**（`cdm8b_default` vs `cdm8b_no_compact`）：40 层插入 40 次 1-CTA 全卡排空倒退 `4.0–4.5 ms/beat`，**已彻底删除死代码**。若未来尝试专家压缩，必须融合在 `route_top8` 内部。
3. **`HERD_MUSA_GDN_VSPLIT_WO=4`**（`cdm8b_vsplit4_exact`）：`leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4,256,false>` 编出 `100 VGPR`（1 CTA/MP），叠加额外量化后慢于默认路径。
4. **直接关闭 `HERD_MUSA_GDN_FUSE_CONV_EPILOGUE=0`**（`cdm8c_probe_nofuse_conv`）：慢于默认融合路径。
5. **`HERD_MUSA_QSA_256T_DUAL=1`（Wave CDM-9D）**：`ov_saw_regq*_256t_dual` 实达 `61–62 VGPR, 2784–2864 B SMEM, priv=0, atom=0` 且严格 0-ULP，但在 IQ2_M 与 UD-Q4_K_XL 上因 256T 并发 warp 与 128T 同档且 SubTile Q 重载均慢于 128T，已收紧为 opt-in 默认 `0`。
6. **`HERD_MUSA_QSA_SPLIT_COLDHOT=1` 与 `HERD_MUSA_CDM_G1_ASYNC_KEEP=1`**：前者已修复 Phase 2 4-warp 重载并收紧默认 `0`；后者存在 pos@50 竞态已彻底删除。
7. **`mp_21` 两条实证微架构反杀陷阱（Wave CDM-9F）**：
   - **GU `subr2` 延迟加载 `q0_hi/q1_hi`**：延迟至 `pass == 0` 屏障后破坏跨 8-tile K-loop 的 L2 延迟隐藏，导致 `22xRouted +0.25 ms`；保留 `q0_hi/q1_hi` 预加载叠加 `s_ti_u.selected` 与零寄存器 `EmptyAcc` 仍精确守在 **`48 VGPR`（4-Cluster）** 且零延迟暴露。
   - **QSA 内循环走 `volatile sa.query`**：每 key 引入 12× volatile SMEM 读且丢失 uniform shared-reg 属性（在 `for (int i < scnt)` 外算 `sa.query` 会触发 LLVM 对 `qh[0..3]` 16 VGPR 全量 LICM，VGPR 反从 65 炸到 100！），`g1_doc1024`/`b2_1280` 暴跌 `-12.7%`；保持 kernel 参数 uniform `query`/`scale` + `__shared__ float2 s_ts[8]` + 拆 `wp[0]/wp[1]` 活区方能以 0 内循环 SMEM 读稳压 **`64 VGPR`**。

### 7.5 Wave CDM-9A ~ CDM-9F-v2 已落盘成果与 `UD-Q4_K_XL` 实测现状（2026-12-13）

- **当前 S80 实测二进制**：`build/musa-mp21/upstream/strata-poly`，**MD5 `06207173854c9c9390581e58b581f002`**（`third_party/upstream` 0 脏行，`tools/verify_modules.py` 21/21 PASS，本轮核心 14 套回归 87/87 PASS，双卡 P2P 零泄漏 `{0:[14196,16335], 1:[14196,16335]}`）。
- **已落盘主要改动**：
  - **CDM-9A**：清理 `QSA_256T`/`MOE_COMPACT`/`G1_ASYNC_KEEP` 死代码；清零 `gdn_leap.hip` `b2` 生产核 `priv=4` 与 `WRITE_Q8` `priv=24/40` 溢出；修复 `QSA_SPLIT_COLDHOT` Phase 2 并设默认 OFF。
  - **CDM-9B / 9C1 / 9C2**：紧凑 H2D + GPU `1→4` 广播 `sym_broadcast_hc_rows_kernel`；`DRBT` 融合 `eh_concat_compact_4096_dptrs`；`blk.40` 64-CTA U8 shared GU；单遍 8 行 `lm_head` 核 `imma_u3_g256_dense_r8_16row_argmax_kernel`（`61 VGPR, 2580 B SMEM`，当前 opt-in `HERD_MUSA_U3_LMHEAD_R8_16ROW=0` 待 `UD-Q4_K_XL` A/B）；`b4/b8` 193-CTA 预量化融合卷积 `imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<4/8>`（`41/46 VGPR, 2580 B SMEM`，默认 ON）。
  - **CDM-9E（E1 + E2 + E3）**：E1 `b2` 预量化融合卷积 `imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel`（**`32 VGPR`** vs 原 `serp_r2` 91 VGPR，隔离 A/B 在 `g1/b2` **6/6 全胜 `+0.44%..+1.32%`**）；E2 `gdn_leap.hip` 标量 `sqrtf` 重排；E3 免 `hold()` + `DRWB` 融合 `eh_concat_compact_4096_ptrs`（**`39 VGPR`**，实测 `emit_keep` 在 `b4` `286.9→161.0 µs (-43.9%)`、在 `b8` `487.2→171.1 µs (-64.9%, -316 µs/beat)`，目前尚被 2.8 ms `DRBT` 并行遮盖）。
  - **CDM-9F-v2（F1 + F2）**：
    - F1：`imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<4/8, true/false, true>` 全压 **`48 VGPR`**（2712/2840 B SMEM, `priv=0, atom=0`，保留 `q0_hi/q1_hi` 预加载）；`down_fw256_dedup_subr2_rN_inline_q512<4/8, true/false, true, true>` 全压 **`46 VGPR`**（1704/1832 B SMEM, `priv=0, atom=0`）。`decode.cu.o` 全表 **411/411 核 `priv==0`**（5 枚含原子）。
    - F2：`attention_overhaul.hip` 将 `top/sum` 迁入 `__shared__ float2 s_ts[8]`、保留 uniform `query`/`scale`、拆 `wp[0]/wp[1]` 活区并升级 `__launch_bounds__(128, 8)` → **`ov_saw_skinny_hot<0/1,false,false>` 与 `ov_saw_skinny_window_hot<0/1,false,false>` 全部砸穿 `64 VGPR, 2936 B SMEM, priv=0, atom=0`**（原 95–96 VGPR，2× 8-CTA/Core 并发！），`ov_saw_skinny_seqs<Turbo3Seqs,false,false>` & `window<false>` 砸至 **`59 VGPR, 2840 B SMEM, priv=0, atom=0`**（注：`<Turbo3SeqsRow const*,false,false>` 仍 `97 VGPR` 未破 64 悬崖）。
- **`UD-Q4_K_XL` 实机对照（`06207173` `cdm9ef_v2` vs `q4kxl_bmtp_qsa128`，`--layer-split 22 --batch-mtp --lookup 0`, `n_new=128`, 20/20 槽与基线逐 token 完全一致）**：

| 套件 | `q4kxl_bmtp_qsa128` 基线 | **`cdm9ef_v2` (`06207173`)** | 净变化 | 归因备注 |
| :--- | ---: | ---: | ---: | :--- |
| `g1_nl` | 68.09 | **68.45 tok/s** | **+0.53%** | E1 + 64-VGPR 128T QSA 净胜 |
| `g1_doc288a` | 68.25 | 68.01 tok/s | -0.35% | 噪声内持平 |
| `g1_doc288` | 62.61 | 62.19 tok/s | -0.67% | 噪声内微落 |
| `g1_doc1024` | 57.72 | **57.99 tok/s** | **+0.47%** | 较初版 F2 `50.42` 反杀 `+7.57` 并超基线 |
| `b2_288` | 120.80 | **121.19 tok/s** | **+0.32%** | E1 + 64-VGPR 128T QSA 净胜 |
| `b2_1280` | 106.97 | **107.11 tok/s**（`prof` `107.76`） | **+0.13%~+0.74%** | 较初版 F2 `93.42` 反杀 `+13.69` 并超基线 |
| `b4_mix` | 171.83 | 170.63 tok/s | -0.70% | `5xQSA` 因 `seqs<Row*>` 丢 1-deep 预取且仍 97v 慢 `+0.12 ms/GPU` |
| `b8_mix` | 228.40 | 227.30 tok/s | -0.48% | `22xShared` (`0.41→0.37ms`)、`22xRouted` (`8.69→8.65ms`)、`17xGDN` (`13.60→13.58ms`) 均赢，被 `5xQSA` (`4.72→4.84ms`) 抵消 |

### 7.6 `UD-Q4_K_XL` 剩余优化收益排序总表（由大到小，基于实机 profile + ELF 核级账本）

> **当前关键路径实测底账（`split=22`, `q4kxl_prof_qsa128` & `cdm9ef_v2_prof`）**：
> - **`b2`**：GPU0 `st0 = 13.46 / 14.23 ms` vs GPU1 `st1 + dr = 13.42 / 14.18 ms`（**双卡紧耦合差 <0.05 ms**，须双卡共用层同步压缩才提速）；
> - **`b4`**：GPU0 `st0 = 17.20 ms`（`17×GDN_head=10.27`, `22×Routed=5.44`, `5×QSA=3.99`）vs **GPU1 关键路径 `st1(15.43) + dr(2.11) = 17.54 ms`**；
> - **`b8`**：GPU0 `st0 = 24.87 ms`（`17×GDN_head=13.58 [41%]`, `22×Routed=8.65 [26%]`, `5×QSA=4.84 [15%]`）vs **GPU1 关键路径 `st1(22.84) + dr(2.80) = 25.64 ms`**（其中 `st1` `lm_head` 读 2 遍 397.3 MB 占 `~1.8–2.2 ms`，`dr` 占 `2.80 ms` 且遮蔽了 E3 省下的 `316 µs` `emit_keep`）。
> - **关键解剖发现**：`[herd-prof-packed]` 的 `17×GDN = 13.58 ms (800 µs/L)` 包裹整个 `Qwen4::layer_head`，单层 14 次 launch 中 **`2×GR (hc_attn+hc_ffn) + router` 占 ~46%（`~370 µs/L`）**、`gdn.proj` 占 `19% (~155 µs/L)`、`gdn.wo` 占 `18% (~145 µs/L)`、`gdn.rec` 占 `16% (~125 µs/L)`；整链实测仅为 S80 Roofline 下界（`~89–99 µs/L`）的 **11%–12%**（8–9× 差距）。

| 顺位 | 优化项 | 当前实测耗时 / 瓶颈（Roofline 倍数） | 核心落地手段（源码锚点） | 预计单拍省时（全模型 / 关键路径） | 受益档位与预期增幅 | 精度/风险 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **#1** | **全 40 层 `2×GR` (`hc_attn + hc_ffn`) 收拢与去重** | `~320 µs/L` × 40 层 = **`~12.8 ms`**（Roofline `13.5–23.3 µs/L`，**14–24× 下界！**）每层 8 launch，含 2× 仅 `2/4/8` CTA 的 `finish_lo_quant` 引发 80 次全卡 CDM 排空 + `hc_ffn` 两遍读写 `r_io/ao_` | ① 将 `imma_gr_finish_lo_quant_kernel`（`imma_repack.hip:4055`）并入 `imma_gr_up_gate_mean_128cta_rN_kernel`（`:4112`）序言（`partials` 仅 40 KiB SLC-hot，0 新增 SMEM 仍 `2644 B <= 3072 B`，全模型直砍 **80 launches/beat**）；② `hc_ffn` `prep_norm_quant`（`:3755`）原位写回已算出的 `r_new`，后续 `up_gate_mean` 改 `UPDATE_R=false` 消二遍读写与 4× `expf` | **全模型 `-3.1 ~ -4.7 ms/beat`**（GPU0 `-1.7 ~ -2.6 ms`，GPU1 `-1.4 ~ -2.1 ms`） | **全并发通吃！**<br>`g1 +5–8%`<br>`b2 +8–12%`<br>`b4 +9–14%`<br>`b8 +8–12%` | **严格 0-ULP**，零权重重排，极低风险 |
| **#2** | **全 30 层 GDN `b.wo` 重构（砍半 33 屏障 + 消 2-pass `fast_quant(4096)`）** | `~145 µs/L` × 30 层 = **`~4.35 ms`**（有效流量仅 4.3 MiB，Roofline `10.5 µs/L`，**13.8× 下界！全链效率最低**）。`256cta<8>` 跑 **16 pass / 33 次 `__syncthreads()`** + 4× `r_grp` 权重重发；前导 `fast_quant(4096)` 仅起 8 CTA 且读两遍 `gated_` | ① **0-ULP 优先档**：`imma_u4_c64_prequant`（`imma_u4_experts.hip:11725`）对 `R=8` 改 `grid=(128, 2)` 每 CTA 4 行（`n_passes 16→8`、屏障 **`33→17` 砍半**、`r_grp 4→2`、4C ~38–42 VGPR）+ `fast_quant_compact_u8_kernel`（`imma_repack.hip:536`）补 `n_in==4096` 1-pass 寄存器化；② **进阶融合档**：`head32_512` 尾部直接输出 per-head-128 `gated_u8 + h_scale/h_sum`，彻底消灭 30 次 `fast_quant(4096)` launch 与 4× 写出 | **全模型 `-2.3 ~ -2.7 ms/beat`**（GPU0 `-1.3 ~ -1.5 ms`，GPU1 `-1.0 ~ -1.2 ms`） | `b8 +5–7%`<br>`b4 +3–5%`<br>（进阶档再省 30 launch 惠及 `b2/g1`） | 优先档 **0-ULP**；进阶档需验 PPL/`acc_pct` |
| **#3** | **GPU1 关键路径双击：`st1` `lm_head` + `DRBT` (`dr`)** | **`b4/b8` 严格关键路径**！① `b8` `st1` `lm_head` 走 `split4` 把 `198.7 MB` 读 **2 遍（`397.3 MB`）** 占 `~1.8–2.2 ms`；② `b4` `st1` 与 `b8` `DRBT`（`104.9 MB` 占 `~0.90 ms`）走 `<4, true>` 掉入 **2C（`73 VGPR`）**；③ `b8` `DRBT` `d_proj_`（16 行）因 `cx.rows<=8` 门控跌出 4C；④ `blk.40` 锁 U8 多读 ~14.2 MB + 多 2 个 shared launch | ① **立即可测现成开关**：实测 `HERD_MUSA_U3_LMHEAD_R8_16ROW=1`（已有单遍 8 行核 **`61 VGPR [3C], 2580 B SMEM`**，直接把 `397.3→198.7 MB` 砍半）+ 评估 `HERD_MUSA_DRAFT_BLK40_U4=1`（须验证 `acc_pct` 无损）；② **0-ULP 源码改**：消灭 `<4, true>` `p0_0..p3_1` 8 VGPR 持留或 `R=4` 走预量化 `<4, false>` (`64v [3C]`) 并向 `<=48v [4C]` 压榨；③ `imma_u8_decode_prequant` `128cta` 扩至 `cx.rows<=16`（`grid.y=2`） | **GPU1 关键路径直降：**<br>`b8` **`-0.8 ~ -1.5 ms/beat`**<br>`b4` **`-0.35 ~ -0.65 ms/beat`**（并逐步解除 `dr` 对 E3 `emit_keep` -316 µs 的遮蔽！） | `b8 +3–6%`<br>`b4 +2–3.5%`<br>（`BLK40_U4` 若无损亦加速 `g1/b2`） | `R8_16ROW`/`<4,false>`/`d_proj_` 均 **0-ULP**；`BLK40_U4` 须测 `acc_pct` |
| **#4** | **全 30 层 GDN 核心状态核 `seqs4` 压 VGPR（`122 → <=64 VGPR`）** | `~125 µs/L` × 30 层 = **`~3.75 ms`**（Roofline `30.7 µs/L`, **4.1× 下界**）。`leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel` 被 **`122 VGPR`** 锁死 1-CTA/MP（`b4` 仅 64 CTA = 50% MP 空转），每行 5 次 512T barrier + 75–94% 线程尾部空转 | ① 用 CDM-9F `s_args` 模式卸除循环常驻指针打掉 `FIXED_ROWS=0` 引发的 +43 VGPR 膨胀（`gdn_leap.hip:3354`）；② 256T Split-V=2（Grid `(64, n_seq)`，`b4` 128 CTA 满载、`<=64 VGPR` 解锁 4-CTA/MP 并发翻倍），避开旧 `VSPLIT_WO=4` 拖累 `wo` 的坑；③ 复核 `seqs4` 强制 `EXACT_SQRT=true`（`:3387`）能否省 1 次 512T 屏障/行 | **全模型 `-1.2 ~ -1.7 ms/beat`**（GPU0 `-0.7 ~ -0.95 ms`，GPU1 `-0.55 ~ -0.75 ms`） | **`b4 +4–5%`（获益最大）**<br>`b8 +3–4%` | 需严格验证 `gdn_leap` 0-ULP 与 4-CTA/MP ELF |
| **#5** | **全 10 层 QSA `b4/b8` `seqs<Turbo3SeqsRow const*>` 压 VGPR（`97 → <=64`）+ 预取回正** | GPU0 `5×QSA = 3.99 / 4.84 ms`（双卡 10 层 `~8.0 / 9.7 ms`）。`g1/b2` 的 `hot/window_hot` 已砸穿 `64 VGPR`，但 `b4/b8` 实跑的 `ov_saw_skinny_seqs<Turbo3SeqsRow const*>` 仍在 **`97 VGPR`** 且 CDM-9F-v2 丢失 1-deep 预取致 `+0.12 ms/GPU` | ① 短期立收 `+0.24 ms/beat`：`ov_saw_regq_scan` 恢复 `float4 qr[4]` + 1-deep 预取；② 根治：消除 `Turbo3SeqsRow const*` 入口全局加载膨胀（将 `row` 标量化或传紧致句柄），令 `<Turbo3SeqsRow const*>` 同步追平 `<Turbo3Seqs>` 的 **`59 VGPR`** 并保预取 | 立即回正 `-0.24 ms/beat`；砸穿 `<=64 VGPR` 后预计再省 **`-0.5 ~ -1.0 ms/beat`**（长上下文按 seqlen 放大） | `b4/b8 +1–4%`<br>长上下文（2k–4k+）收益成倍放大 | **0-ULP** |
| **#6** | **全 30 层 GDN `proj`（L6）193-CTA 尾波消除 + 降 barrier** | `~155 µs/L` × 30 层 = **`~4.65 ms`**（Roofline `33.1 µs/L`, **4.7× 下界**）。`193 CTA = 128 + 65` 尾波半空 + `R=8` 跑 8 pass / 15 barrier + 前导 8-CTA `fast_quant(2048)` | `imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<8>`（`imma_repack.hip:10490+`）切 `grid=(193, 2)` 4 行/CTA（barrier `15→7`、386 CTA 满波）或微调 CTA 对齐 128 倍数 | **全模型 `-0.7 ~ -1.1 ms/beat`**（GPU0 `-0.4 ~ -0.6 ms`，GPU1 `-0.3 ~ -0.5 ms`） | `b8 +2–3.5%` | **0-ULP** |
| **#7** | **40 层 Routed MoE (`22×Routed`) 与 `moe_router` 精细化** | GPU0 `22×Routed = 5.44 / 8.65 ms` + `moe_router ~55 µs/L`。GU (`48 VGPR` + `q0_hi` 预加载) 与 DOWN (`46 VGPR`) 均已稳落 **4-Cluster 48-VGPR 悬崖**，继续压 VGPR 边际收益极小 | 探索 `b4/b8` 跨专家去重/去空桶或 O-05 无额外量化变种、微调 `moe_router` 64-CTA 启动延迟 | `~0.3 ~ 0.6 ms/beat` | `b4/b8 +1–2%` | 中等复杂度，排在 #1–#6 之后 |

- **已核实无剩余空间（勿再投入）**：
  - `22xShared`（`0.37–0.39 ms`）：主层 40/40 均为 U4，已 100% 走 `SharedAppend` 融进 `moe_card`（**0 独立 launch**），实测耗时为空事件探针底噪；
  - `22xTail`（`0.43–0.47 ms`）：20/22 层已 defer 进下层 GR，仅 `blk.0`/`blk.21` 实跑 2 次轻量 4C 核（~50 µs），其余为空事件探针底噪。

- **建议立即推进顺序（Wave CDM-9G，局部止血项）**：
  1. **5 分钟零代码快赢验证**：在 `UD-Q4_K_XL` 上先跑 `HERD_MUSA_U3_LMHEAD_R8_16ROW=1` 与 `HERD_MUSA_DRAFT_BLK40_U4=1` A/B（验证 `b8` 立即 `+2~3%` 与 `BLK40_U4` 接受率是否无损）；
  2. **第一大攻坚波（#1 + #2）**：先打 **#1 全 40 层 `2×GR` 融合 `finish_lo_quant` 进 `up_gate_mean` 序言（直砍 80 launches/beat！）+ 消 `hc_ffn` `r_io/ao_` 二遍读写**，紧接着打 **#2 `b.wo` `R=8` `grid=(128,2)` 屏障砍半（33→17）+ `fast_quant(4096)` 1-pass**；
  3. **第二大攻坚波（#3 + #5 + #4）**：修复 `st1/DRBT` `<4,true>` 2C 掉档与 `d_proj_` 16 行退化、回正并压低 `QSA seqs<Row*>`，随后攻关 `GDN seqs4` `122→<=64 VGPR`；
  4. **收尾归绿与完整验收**：同步 5 个因 CDM-9E 演进滞后的历史 unittest 锚点（`m10n3`/`m3_o13b`/`m4e1`/`n15a`/`n1b`），跑齐 `UD-Q4_K_XL` 完整 512-token 口径验收。

### 7.7 终极北极星：双流 (`B=2`) 最快——第一性原理物理天花板与范式级大路子地图（2026-12-13）

> **最高目标锁定（用户拍板）**：**双流（`B=2`，覆盖 `b2_288`、`b2_1280` 及长上下文双并发）做到物理极限最快！**
> **警示**：§7.6 的 #1–#7 仅为现有框架内 `+25%–45%` 止血项；全局审视下，当前双流实测 `121.2 / 107.1 tok/s` 仅跑出双卡硬件持续带宽（`815.5 GB/s`）的 **`23%–25%`**（距现有 PP=2 极限差 **`4.0×`**，距双卡理想极限差 **`5.4×–6.5×`**，距压缩+树投机极限差 **`8×–9×`**）。后续所有立项必须以**双流（`B=2`）实测吞吐与延迟跃迁**为第一准绳。

#### 1. 驱动 API 核准硬件底账（`libmusa.so` + `mthreads-gmi` + `lspci -tv`）
- **计算与缓存**：每卡 **`32 MP`**（`4,096 MUSA cores`, `warpSize=128` = `4×32` Cluster）, `1.80 GHz`, FP32 `14.75 TFLOPS`, DP4A INT8 `59.0 TOPS`（IMMA `59–118 TOPS`）；**`L2=0`**、片上 **`2 MiB SLC`**；`ASYNC_ENGINE_COUNT=1`（实测支持 Copy∥Compute 异构重叠 `1.23×`）；单卡总显存 `16,384 MiB`，MUSA 上下文初始化后**实余 `14,196 MiB (13.86 GiB)`**。
- **带宽与互连**：GDDR6 `14000 MT/s × 256-bit` = 单卡理论 `448.0 GB/s` / 实测持续 **`407.75 GB/s`**；双卡理论 `896.0 GB/s` / 实测持续 **`815.5 GB/s`**；Roofline 算术强度拐点 **`145–289 Ops/Byte`**。
- **PCIe 实况**：宿主机 `Xeon E5-2698B v3`（Haswell-EP, PCIe Gen3）。Root Port `00:02.0`（GPU0）与 `00:03.0`（GPU1）硬件上限均为 `Gen3 x16`，但 **GPU0 当前仅协商在 `PCIe Gen3 x8`（理论 `~7.88 GB/s` / 有效 `~6.5 GB/s`）**，GPU1 为满血 `Gen3 x16`。

#### 2. `UD-Q4_K_XL` 精确字节底账（与实机 `8581/7411 MiB` 日志误差 `0 MiB`）
- GGUF `36.17 GB` 中 **`11.52 GB` 为 CPU 侧 `per_layer_token_embd`**；入 GPU 的 40 层主干权重（当前 U4 专家 / U8 HC / U3 `lm_head`）总计 **`16.49 GiB`**：
  - Dense 40L + `out_hc` + `ple` = **`1,092 MiB (1.14 GB)`**（其中 40 层 `2×hc` 全锁 U8 独占 **`383 MB = 34%`**！）；
  - `lm_head` (`output.weight` U3_g256) = **`198.66 MB (190 MiB)`**（草稿 131k = `104.86 MB`）；
  - 40 层 10,240 路由专家：**U4 = `15.24 GiB`**（`1.598 MB`/个）｜**U3 = `11.72 GiB`**（`1.229 MB`/个，总重 **`12.97 GiB`** 紧贴单卡 `13.86 GiB`）｜**U2 = `7.97 GiB`**（`0.836 MB`/个，混合 U2.5 总重 **`~11.0 GiB`** 可稳装单卡留足 `2.8 GiB`！）。
- 单 token 激活参数 `3.28 B`；双流 `B=2` 算术强度仅 **`5.4 Ops/Byte`（1-MTP `M=4` 仅 `7.5 Ops/Byte` << `145` 拐点）**，绝对深度 Memory-bound。

#### 3. 双流 (`B=2`) 全范式物理天花板 vs 当前实测（`407.75 / 815.5 GB/s` 持续带宽基准）

| 范式与格式配置 | `b2_288` 物理天花板 | `b2_1280` 物理天花板 | 当前实测 | 相对当前倍数 | 核心物理差异 |
|---|---:|---:|---:|---:|---|
| **当前 PP=2 Tik-Tok (U4/U8/FP16) NoDraft** | `419.1 tok/s` | `418.0 tok/s` | **`100.7 / 93.4`** | **4.2×–4.5×** | 半批 `Bh=1` 令 Dense+LMh 读 **2 遍 (`1.55×` 流量放大)** |
| **当前 PP=2 Tik-Tok (U4/U8/FP16) 1-MTP** | **`493.7 tok/s`** | **`492.6 tok/s`** | **`121.2 / 107.1`** | **4.1×–4.6×** | `Bh=1, M=2`，单卡有效带宽仅 **`92–103 GB/s (23–25%)`** |
| **`TP+EP=2` (现 U4 无损格式) NoDraft** | **`531.2 tok/s`** | **`529.4 tok/s`** | — | **5.3×–5.7×** | 两卡合力跑完整 `B=2` 批，**彻底消灭 `1.55×` 双读税**（含 `0.72 ms` P2P） |
| **`TP+EP=2` (现 U4 无损格式) 1-MTP** | **`639.9 tok/s`** | **`638.1 tok/s`** | — | **5.3×–6.0×** | 完整 `M=4` 批 + 双卡分担 `dr`（含 `0.72 ms` P2P） |
| **`DP=2` 单卡全模型 (U2.5 专家+U4 HC+FP8 GDN) NoDraft** | **`541.1 tok/s`** | **`539.2 tok/s`** | — | **5.4×–5.8×** | **零 PCIe 通信、零切层气泡**，双卡独立满速各跑 1 流 |
| **`DP=2` 单卡全模型 (U2.5+U4 HC+FP8 GDN) 1-MTP** | **`696.3 tok/s`** | **`694.2 tok/s`** | — | **5.7×–6.5×** | 零跨卡 + 双缓冲指针交换免 `snap` 写 |
| **`DP=2` 压缩 + 多步树状投机 (`τ=2.8`, draft `0.6ms`)** | **`966.7 tok/s`** | **`964.6 tok/s`** | — | **8.0×–9.0×** | 每流验证 4 节点树，打破单步 `wlen=2` 天花板 |
| **`TP+EP=2` 压缩 (U3+U4 HC+FP8) + 多步树投机 (`τ=2.8`)** | **`1,019.1 tok/s`** | **`1,016.7 tok/s`** | — | **8.4×–9.5×** | **双流物理终极顶峰：单流有效 `~500 tok/s` × 2 流！** |

> 附全并发参考（NoDraft，当前格式 `2-card / PP=2 / 实测`）：`B=1` `424.5 / 223.8 / 57.1`；`B=4` `916.3 / 647.9 / 144.1`；`B=8` `1,176.8 / 880.2 / 220.9`；`B=64` `2,635.0 / 1,724.3 / —`（压缩可达 `4,248 tok/s`）。

#### 4. 为何当前差 4×–9×？——子系统效率 X 光与双流四层失血
实测 GPU0 (`b8_mix` 归一化参照；待探针 B 补齐 `b2_288 / b2_1280` 逐核实测)：
- **`1×lm_head`（对照）**：`392.0 GB/s`（**96.1% 峰值**, `1.04×`）；
- **`22×Routed MoE (+Shared)`**：`216–255 GB/s`（**53%–63% 峰值**, `1.6×–1.9×`）——已近屋顶，微调 VGPR 边际收益极低；
- **`17×GDN_head (+34×GR+17×rt)`**：**`56.0 GB/s`（13.7% 峰值，慢 `7.3×`！）**；
- **`5×QSA_head (+10×GR+5×rt)`**：**`30.8 GB/s`（7.6% 峰值，慢 `13.2×`！）**。

**双流 `B=2` 专属四层失血**：
1. **核碎片 + 同步 + 激活往返墙（吃掉 `~3.8×–4.5×`）**：每层 14–17 核（全模型 600+ 串行 launch）、大量 `2/4/8` CTA 微核与 15–33 次核内屏障，在 `L2=0 / 2 MiB SLC` 上导致 `GDN_head` 与 `QSA_head` 仅占 28% 流量却吞掉 66% 时间；
2. **`PP=2 Tik-Tok` 在 `B=2` 上最痛的 `1.55×` 半批双读税**：每拍仅跑 `Bh=1`，全部 Dense + `lm_head` 读两遍且 `st0=13.46 ms` vs `st1+dr=13.42 ms` 死咬；
3. **`B=2` 被硬编码锁死在 1 步 MTP (`wlen=2`)**：即使 `acc=68%`，单拍产出上限锁死在 `1.68 tok/beat`（且每拍付 `1.62–1.72 ms` `dr` + 1 份 `snap` 写入）；
4. **肥胖字节未压**：`hc_*` U8 占 Dense 34% (`383 MB`)、U4 专家占 15.24 GiB 卡死单卡装载、FP16 GDN state + `snap` 占 3× 读写。

#### 5. 双流 (`B=2`) 冲顶 5 大范式级主攻路线（按对 `B=2` 的杠杆大小排序）
1. **主线 1（必经地基，`B=2` 先冲 `250–320+ tok/s`）——层内粗粒度垂直大融合 / Mega-Kernel**：把每层 `GDN_head`（10+ 核）与 `QSA_head`（8+ 核）彻底重塑为 4–5 个满波大核（`GR` 4→1~2、`GDN_rec+quant+wo` 消除 33 屏障与 `fast_quant(4096)`、`QSA` 消灭 `idx_k_proj` 冗余与多段割裂），把 `GDN/QSA` 有效带宽从 `7.6%–13.7%` 拉上 `50%–65%`！
2. **主线 2（打破 `wlen=2` 天花板，`B=2` 冲 `400–600+ tok/s`）——双流多步树状投机（Speculative Tree + 混合 Suffix/Prompt 树 + 超轻草稿）**：在 `B=2` 深度 Memory-bound 区间，把单流验证窗口从 `wlen=2` 扩至 `wlen=4..6`（树分支验证 + 零成本 Suffix/N-gram 融合 + 探索轻量多步草稿/异步 Draft∥Verify），将有效接受长度从 `1.68` 推至 **`2.8–4.0`**，并采用 GDN 双缓冲指针切换免 `snap` 写入！
3. **主线 3（彻底消灭 `B=2` `1.55×` 半批双读税，`+30%–50%` 结构红利）——设备端零 Host P2P 自旋 `TP+EP=2`**：两卡合力运行完整 `B=2`（`M=4..8`），前提是实测设备端 P2P 4–8 KiB AllReduce 单次延迟 `L_p2p < 10 µs`（80 次总计 `< 0.85 ms`）。
4. **主线 4（抬高物理屋顶 `+35%–50%` + 解锁零 PCIe `DP=2`）——四维字节压缩**：Zero-LUT U3 / 混合 U2.5 专家（装入单卡 `13.86 GiB` 彻底解锁零通信 `DP=2`）、GDN State FP16→FP8/INT8 (`-50%`) + 双缓冲免 `snap` (`-33%`)、攻破 `O-12` `hc_*` 分组/SmoothQuant U4 (`-192 MB`)。
5. **主线 5（长上下文 `b2_1280 → b2_32k+` 保底线）——QSA 极速化与 Lightning Indexer 激活**：彻底修复 `b2_1280` 相对 `b2_288` 掉速 `14 tok/s` 的 QSA 瓶颈（1280 token 才多 `10 MB` KV 却慢 `0.77 ms`，等效带宽仅 `13 GB/s`！），长上下文激活 `indexer (top_k=2048)`、短上下文完全跳过 `idx_k_proj`。

#### 6. 立项前置三大实机物理探针（2026-12-13 立即执行）
- **探针 A（裁决主线 3）**：实测 `mp_21` 设备端零 Host P2P 自旋 `4/8/16 KiB` AllReduce 真实 `L_p2p` (µs)（80 轮总耗时）。
- **探针 B（解剖主线 1 & 主线 5）**：在 `b2_288` & `b2_1280` 上实测 `PROFILE_STAGE=3 + PROFILE_GDN=1 + PROFILE_GR=1` + `mp_21` 核碎片/小 CTA 排空微基准，把 `13.46 ms` 和 `14.23 ms` 精确拆到每一个 kernel！
- **探针 C（裁决主线 4 `DP=2` 可行性）**：实测 `UD-Q4_K_XL` 切 `HERD_MUSA_U3_EXPERTS=1` 后的单卡总 VRAM 占用、质量与 `b2` 速度，外加零代码快验 `BLK40_U4=1` 对 `b2` `dr` 缩时与 `acc_pct` 的真实影响。

---

### 7.8 三大物理探针、`STAGE=2` 剖析、Wave CDM-9G-1 收口与双流总攻裁决（2026-12-13）

1. **Wave CDM-9G-1 收口（`features/grouped-moe/src/imma_repack.hip`, `e3d6e6d88dd9eae805c28660fd6960f7`）**：
   - 将全 40 层 `2×GR` 的 `imma_gr_prep_norm_quant_kernel<WRITE_R_INPLACE=true>` + `imma_gr_finish_up_128cta_rN_kernel` (`45 VGPR, 1124/1652/2708 B SMEM, p=0, a=0`) 编译并在 S80 同二进制实机 A/B 验证，20/20 与基线逐 token 一致，但因把 `finish_lo_quant` (`22 VGPR, grid=rows`) 塞入 128 CTA 造成 128× 冗余 `rows×2048` 规约且将 `up_128cta` 从 `20–31 VGPR` 跨过 `32 VGPR` 阈值拉高到 `45 VGPR`，全 8 项均倒退 `-1.3%..-6.1%`（`b2_288 119.36 vs 121.38`, `b8_mix 213.38 vs 228.05`）。
   - 据此按 Anti-Goodhart 原则将 `HERD_MUSA_GR_FUSE_FINISH` **默认值改为 `0`（opt-in `1`，非法值继续 fail-closed `abort`）**；默认回归 Smoke 完全持平 `9ef_v2`（`g1_nl 68.46, b2_288 120.89, b2_1280 106.96`, 20/20），本地 `verify_modules.py` 21/21、`musa_wave_cdm9g_gr_fuse_finish_test.py` 4/4 与 9 项 GR 回归 67/67 全过。
2. **远端三大物理探针与 `STAGE=2` 硬件真相（2× MTT S80 `mp_21` 实测）**：
   - **探针 A（设备端 Zero-Host BAR2 自旋 AllReduce — 主线 3 `TP+EP=2` 彻底绿灯）**：
     - 注意 `musaMemcpyPeer` 在 MUSA 4.3 报错 `Export semaphore -22` 不可用（须用 `EnablePeerAccess + cudaMemcpyDeviceToDevice`）；D2D UVA `4–16 KiB` DMA 延迟 `24.7–25.2 µs`，`4 MiB` `0→1=6.37 GB/s` / `1→0=5.08 GB/s` / 双向聚合 `10.03 GB/s`（验证 GPU0 `PCIe Gen3 x8` 上限，`0000:02:00.0` `cur_spd=8.0 GT/s x8`，GPU1 为 `x16`）。
     - **设备端 BAR2 自旋 AllReduce 80 轮实测（`err=0/0, max_diff=2.38e-7`）**：Persistent 单次启动总计仅 **`0.609 ms (4 KiB)` / `0.714 ms (8 KiB)` / `0.971 ms (16 KiB)`**；80 节点 MUSA Graph 总计仅 **`0.883 ms (4 KiB)` / `1.075 ms (8 KiB)` / `1.360 ms (16 KiB)`**（即 `11.0–17.0 µs/ar`），较双流 `TP+EP=2` 消掉 `1.55×` 半批双读税与带宽翻倍省下的 `>10–15 ms` 小了一个数量级！
   - **探针 B1（Launch Wall & 小 CTA 排空税）**：
     - 16 MiB 读取拆 `1 / 4 / 16 / 64 / 256` 串行 Graph 核耗时从 **`47.7 µs (351.8 GB/s)` 暴跌至 `1,032.7 µs (16.2 GB/s)`（慢 `21.6×`！）**；MUSA Graph 固定串行核发射墙 **`~4.03 µs/核`**（普通流 `~6.9 µs/核`）。
     - `200×64 KiB` 微核：`grid=1` 高达 **`11.29 µs/核` (`5.8 GB/s`)**、`grid=2` **`7.60 µs/核` (`8.6 GB/s`)**、`grid=32..128` 降至 `4.08 µs/核` — 直接解释了 `GDN`/`QSA` 中大量 `2-CTA fast_quant` 微核的巨大延迟黑洞。
   - **探针 C & D（零代码实测证伪伪命题，明确双流路线取舍）**：
     - `C1 (DRAFT_BLK40_U4=1)`：`blk.40` 原默认已打包 U4，开开关反而走慢路径（`g1 -3.6%`, `b2 +0.44%`）；
     - `C2 (U3_LMHEAD_R8_16ROW=1)`：`b8_mix` 倒退 `-7.71%`，继续保持关闭；
     - `C3 (HERD_MUSA_U3_EXPERTS=1)`：`41` 层专家合计 **`12,302 MiB`**（`6,601 + 5,701 MiB`, `300.05 MiB/L`），`b2_1280` 提速 `+5.18%` (`112.51 tok/s, acc=70.3%`)，但 `g1 -8.1%`（旧 U3 核 `67–82 VGPR` 1-Cluster）且与 U4 前缀 `exact=[4]` / `[1, 4]` 分歧；
     - `D1 (HERD_MUSA_IMMA_HC=u4)`：即使在 Wave N1 修复 `smooth` 乘法后仍 **`exact_prefix=[0]` 且 `g1_doc1024 acc` 暴跌至 `25.5%`**——彻底证实若做 HC U4 必须改用 **分组 `U4_g128 (down)` + `U4_g64 (up)` + `inject/out_hc` 保留 U8**（不可用全局 per-row + 盲目 `smooth`）；
     - `D2 (单卡 DP=1 全 40L U3 + U3_WQKV --prompt-batch 256 --no-draft)`：**直接证实单卡 `14,196 MiB` 装不下全 U3**（`12,002 MiB need vs 11,937 MiB budget`，触发 adaptive trim 只装 `5,984/10,240` 专家跌至 `16.48 tok/s`），因此不做 `U2` 有损激进压缩时 **`DP=2` 不可行**，**主线 3 (`TP+EP=2`) + 主线 1/5（核融合）+ 主线 2（多步投机）锁定为双流核心方向**。
   - **`STAGE=2` 分层剖面（`g1_doc1024`）**：`GPU0 (L0..21)` `17×GDN=6.21 ms (0.365/L)`、`5×QSA=3.46 ms (0.692/L!)`、`22×Routed=3.63 ms (0.165/L)`；`GPU1 (L22..39)` `13×GDN=4.57 ms`、`5×QSA=3.38 ms (0.676/L!)`、`18×Routed=3.17 ms`、`Output=0.72 ms`。
3. **下一步双线总攻布局（Wave CDM-10A + CDM-10B）**：
   - **CDM-10A（0-ULP 核消灭与 QSA 治本，PP=2 与 TP+EP=2 共通红利）**：① 30L `b.wo` 256-CTA 两遍流式内联 `4096` 量化（消 `30×2-CTA`，稳守 `<=48 VGPR` + `<=3072 B` SMEM）；② 30L `conv_r2` 两遍流式内联 `2048` 量化（消 `30×2-CTA`，`<44 VGPR`）；③ 10L QSA `256T` 分半 Wave-Split `Shared-KV2`（消 `b2_1280` 2× 冷 KV 重读与 9 barriers→4–5 + `256-CTA inline-mulsig wo`）；④ MoE `DEDUP_INLINE_ROUTE` 压 `65→<=64 VGPR`（消 `40×2-CTA`）+ `B=2` 接入 `SuffixDrafter`/GDN Ping-Pong。
   - **CDM-10B（主线 3 双流 `TP+EP=2` 对称零 Host 原型）**：两卡共跑 `M=2/4` 整批，GDN (`16/2`, `32/2`) / QSA (`16/2`, `2/2`) / MoE (`128+128` 全局 Top-8 + `-1` Sentinel + `50/50 Shared`) / `lm_head` (`C-D14`) 全对称切分 + 80 次 BAR2 AllReduce（`~1.0–1.3 ms`），彻底消灭 `1.55×` 半批双读税。

---

### 7.9 Wave CDM-10A 同二进制 S80 隔离实测与 `mp_21` 反广播定律（Anti-Broadcast Law）（2026-12-13）

1. **Wave CDM-10A 实现、ELF 审计与同二进制 S80 单项隔离 A/B（`aacc644a83601cd1e551e3768b858957`, 全部 `priv=0, atom=0, match=2/2` 0-ULP）**：
   - 基线（全关 `v1_off`）：`g1_nl 68.13 tok/s` | **`b2_288 121.07 tok/s`** | **`b2_1280 107.84 tok/s`**（`p2p_after == p2p_before` 零新增泄漏）。
   - `HERD_MUSA_MOE_DEDUP_INLINE_ROUTE=1`（解锁 `SPLIT_PROJ && INLINE_TOP8`，`gu_sk2_dedup` 砸穿至 **`35 VGPR / 2,648 B SMEM`**）：`b2_288 112.11 (-7.40%, +1.13 ms)` / `b2_1280 100.41 (-6.89%, +1.10 ms)`。
   - `HERD_MUSA_WO_256CTA_INLINE=1` + `HERD_MUSA_MULSIG_256CTA_INLINE=1`（256-CTA 两遍流式内联 4096 量化，`70/83 VGPR / 2,644 B SMEM`）：`b2_288 115.12 (-4.91%)` / `b2_1280 102.50 (-4.95%)`。
   - `HERD_MUSA_GDN_INLINE_R2=1`（193-CTA 两遍流式内联 2048 量化，`61 VGPR / 2,644 B SMEM`）：`b2_288 120.68 (-0.32%)` / `b2_1280 107.65 (-0.18%)`。
   - `HERD_MUSA_QSA_SHARED_KV2=1 / 2`（`__launch_bounds__(256, 4)` + 紧凑 `s_args` + V0/Softmax 重叠，`101 → 74 VGPR / 3,048 B <= 3,072 B`）：`b2_288 120.13 / 120.02 (-0.78%/-0.87%)` / `b2_1280 106.26 / 106.42 (-1.47%/-1.32%)`。
2. **铁律沉淀 —— `mp_21` 反广播定律（Anti-Broadcast Law，4 次独立实机实验 100% 证伪）**：
   - 在 `32 MP / L2=0 / 2 MiB SLC` 的 MTT S80 上，一次独立 `grid=2` 规约核（`lo_quant` / `fast_quant` / `mulsig` / `route_top8`）仅需 `~7.6 µs`，读激活 1 遍写 4–8 KiB Compact-U8 进 SLC，下游 128–272 CTA 满波核得以维持 `28–35 VGPR`（4-CTA/MP）满速运行；
   - 强行把 2-CTA 规约广播进下游 128–272 CTA 重算（即便 `MoE` 已压到 `35 VGPR`），会在 32 MP 上放大 `128×–272×` 冗余算力、数千次屏障与额外 SLC 读流量，**4/4 项全部比分离 2-CTA 核慢 `-0.3% ~ -7.4%`**；
   - 同样地，`QSA_SHARED_KV2` 在 `M=2` 仅 `16` 个 split 合并为 `32 CTA`（1.0 wave）时，每 CTA 256 线程加倍单线程压力反而抵消了 2× KV 复用。
3. **Anti-Goodhart 收口与战略全面转向**：
   - 将 `HERD_MUSA_WO_256CTA_INLINE`、`HERD_MUSA_MULSIG_256CTA_INLINE`、`HERD_MUSA_GDN_INLINE_R2` 全部收紧为 **opt-in 默认 `"0"`（保留 fail-closed 校验与完整 0-ULP 单测）**，停止一切 `PP=2` 局部广播微融合内卷；
   - **立即全面转向真范式级加速**：① **Wave CDM-10B（主线 3：`B=2` 对称零 Host BAR2 自旋 `TP+EP=2`，彻底消灭 `PP=2` `1.55×` 半批双读税并让两卡带宽并行聚合）**；② **Wave CDM-11（主线 2：`B=2` 零成本 Suffix/多步投机打破 `wlen=2` 天花板 + GDN Ping-Pong）**。
---

### 7.10 Wave CDM-10B 真机打穿、`PP=2` vs `TP+EP=2` 物理实证裁决与双流 `B=2` 冲刺 `165–220+ tok/s` 三大核弹（2026-12-14）

1. **Wave CDM-10B（对称零 Host BAR2 自旋 `TP+EP=2`，opt-in `HERD_MUSA_SYM_TP2=1`）全精度真机闭环**：
   - 完整实现 `musa_sym_tp2.{hpp,hip}` + `seams.cpp` + `imma_u4_experts.hip` + `saw4.hip`/`seams_cuda.cpp`（QSA 半宽 `n_head=8, n_kv=1`），全程零修改 `third_party/upstream/`，双卡显存零泄漏（`14196/14196 MiB`，`atexit`/`set_terminate`/`SIGTERM`/`SIGINT` 安全回收）。
   - 真机连续排查并修复 4 颗静默数值/死锁地雷（其中 3 颗已写入 `musa_wave_cdm10b_sym_tp2_test.py::test_r7_*` 永久回归锁）：
     1. Prompt 预填充走 `Engine::read()` 而非 `Engine::eval()`，须钩 `Engine::read` 并发锁步双卡防 BAR2 死锁；
     2. Qwen4 GDN V→K 映射为 **模配对 `hk = h % k_heads`**（`k=0..7 ↔ v=0..7,16..23`），绝非连续分组；
     3. GR 残差写回门控为 **`gw = 2.0f * sigmoid(inj[h] / hc)`**，不可直接乘原始 `inj[h]`；
     4. `quantize_x_u4_perrow_tiled_kernel` 的 `v4_cnt = per >> 2` 在半宽 `sh_down (n_in=256)` 退化为 0 次循环致输出全 0，改为 `for (v = tid; v < (n_in >> 2); v += 128)` 修复。
   - **真机实测结果（2× MTT S80, `UD-Q4_K_XL`, `--kv q8_0`）**：
     - 精度 100% 打通：`b2_288 acc=75.00%`、`b2_1280 acc=76.26%`、`g1_288a acc=50.0%`（vs 基线 `45.3%`）、`g1_nl acc=41.3%`（vs 基线 `40.7%`）；
     - **Prefill 全面反超**：`prompt 288 = 452 tok/s (+11.2%)`、`prompt 66 = 101.7–158.9 tok/s (+8%~+27%)`；
     - 升级 **Multi-CTA 128T `float4` 向量化 BAR2 AllReduce** + 半宽快核（`inline_q256`、`gdn_scale<16>`、`mulsig_2048`）后，`tail_ar2 (n=4)` 从 **`12.68 ms → 2.158 ms`（-5.9×）**，40 层 `ar1` 仅 `1.656 ms`（80 次 BAR2 总通信仅 **`3.8 ms`**），`b2_288` 从 `56.67 → 70.82 tok/s`（`verify = 38.87 ms`）。
2. **第一性原理实证裁决 —— 为什么在 2× MTT S80 (`32 MP`) 上双流 `B=2` 最快架构是 `PP=2 Tik-Tok` 而非 `TP+EP=2`**：
   - `TP+EP=2` 迫使**两张卡都完整跑 40 层**（不可切分的 `80× GR = 13.0 ms` + `40× Router = 3.2 ms` + `80× BAR2 = 3.8 ms`，且 MTT S80 小矩阵延迟受限区权重砍半仅省 `7%–15%`），理论下界锁死在 `~26 ms`（实测 `38.87 ms`）；
   - **`PP=2 Tik-Tok` 在 `B=2` 下天然双卡 100% 满载且每卡只跑 20 层**（Launch Wall、GR、Router 物理砍半！），同机 `split=22` 实测 `b2_288 = 119.5–123.8 tok/s`（`beat=13.35–13.62 ms`, `st0=11.35 ms`, `st1=11.56 ms`, `wait_dr=1.64 ms`），`b2_1280 = 106.9–115.6 tok/s`（`HERD_MUSA_U3_EXPERTS=1` 下 `b2_1280` 可达 `111.7–112.5 tok/s`）。
   - **裁决**：保留 `HERD_MUSA_SYM_TP2=1` 作为全精度零泄漏 opt-in 资产（Prefill `+11%`），全部进攻火力全面聚焦 **`PP=2 Tik-Tok` 双流 `B=2` 冲刺 `165–220+ tok/s`**！
3. **`UD-Q4_K_XL` `hc_*` GGUF 实测 SNR 铁证（攻破 `O-12` 的定量蓝图）**：
   - 全 40 层 `blk.0..39.hc_{attn,ffn}_{down_inject,up}.weight` 与 `output_hc_{down,up}` 均为 `Q8_0`；`blk.0.hc_ffn_down_inject` 4 流幅值比达 **`6.6×`**（`seg4_max=[0.40, 0.37, 0.53, 2.42]`），导致旧 per-row `U4_row` 崩到 `6.40 dB`（最后 4 行 `inject` 仅 `4.88 dB`）；
   - 非对称分组 U4 实测 SNR 暴涨 `+11~13 dB`：
     - **`asym_g64`**（4.5 bit/wt, 带宽 `-43.8%`）：`hc_down` 正文 **`18.67–20.15 dB`**、`hc_up` **`18.52–19.35 dB`**（达标准 `Q4_K` 精度）；
     - **`asym_g128`**（4.25 bit/wt, 带宽 `-46.9%`）：`hc_down` 正文 **`16.95–18.98 dB`**、`hc_up` **`16.99–18.23 dB`**；
     - 最后 4 行 `inject` 仅占 `1.5%` 体积，零成本保留 `U8`（`30–37 dB`）。
4. **双流 `B=2` 冲刺 `165–220+ tok/s` 三大核弹路线图（按落地顺序）**：
   - **核弹 #1（`0` 精度损，目标 `123 → 140–145+ tok/s`）**：① `blk.40` 自身瘦身（`1.64 → ~0.9 ms`：解禁 `il>=40` `hot_tail`/短窗、合并 `DRW2` Phase A `wk/wv`、`blk.40` `r=1` 放行 `gr_fast_min_rows=1`、高频 Top-48k/64k 词表重排）；② **GPU0 镜像驻留 `blk.40 + lm_head`（`~171 MB`，`split=21` 尚余 `3.7 GiB`）**，`stage1(A)` 末尾经 BAR2 推 `hn(A)` (`8–16 KiB`, `<10 µs`) 给 GPU0，GPU1 零气泡立启 `stage1(B)` 与 GPU0 `draft(A)+stage0(A)` 100% 并发，总拍长从 `dr + max(st0, st1)` 变为 **`max(dr + st0, st1)`**！
   - **核弹 #2（攻破 `O-12`，`--lookup 0` 目标 `145 → 165–180+ tok/s`）**：40 层 `2×GR` 落地无损 **`asym_g64` / `asym_g128` U4 + `inject` 4 行/`out_hc` 保留 U8**（`383 → ~210 MB`，砍半占全拍 `37%` 的 `2×GR` 带宽墙）。
   - **核弹 #3（治本 `b2_1280` + 真实多步窗口，目标 `220–260+ tok/s`）**：① QSA Wave-Split `Shared-KV2 <= 64 VGPR` 拉平 `b2_1280`；② `B=2` `musa_sym_pp_bgen_mtp_tiktok` 接入 `MTP + SuffixDrafter` 混合投机（`wlen=2..8`，`<5 µs` CPU 0 倒退保底 + 放开 `row0_preloaded && t > 3` + GDN Ping-Pong 免 D2D 回滚）。

---

### 7.11 本轮（2026-12-14）Wave CDM-11 → CDM-15 来龙去脉、实测账本与移交清单

> **交接约定**：本节记录本轮的**全部代码落盘、真机实测数字、未完成项与已知失败**。§7.4「已实测证伪」中的条目仍有效；本节新增内容一律遵守「未穷尽变通法不得进 CLOSED-FALSIFIED」的铁律。

#### 7.11.1 本轮落盘的新文件（全部零修改 `third_party/upstream/`）

| 文件 | 内容 | 状态 |
|---|---|---|
| `features/grouped-moe/src/musa_sym_tp2.{hpp,hip}` | 对称零 Host BAR2 自旋 `TP+EP=2`（`HERD_MUSA_SYM_TP2=1`）：双槽 Ping-Pong Multi-CTA 128T `float4` AllReduce、单核融合 `Combine+AR+GRWrite`、奇偶路由过滤、分段平衡 `lm_head`、`SymTp2PeerWorker`、Mystery-2 零泄漏析构 | **已真机验收（opt-in）** |
| `features/grouped-moe/src/imma_gr_u4_asym.{hpp,hip}` | 40 层 `2×GR` 非对称分组 U4（`HERD_MUSA_GR_U4_ASYM=g64\|g128`）+ 尾部 4 行 S8 `inject`；含 `prep/down/finish_lo/up_gate_mean` 四核 + `fused_norm_down` 2-launch 变体 | **已真机验收（opt-in）** |

新增测试（均为本轮 QA 编写的独立对抗性套件）：

`musa_wave_cdm10b_sym_tp2_test.py`(9) · `musa_wave_cdm11_gpu0_draft_test.py`(11) · `musa_wave_cdm12_gr_u4_asym_test.py`(6) · `musa_wave_cdm12b_fused2_test.py`(4) · `musa_wave_cdm13a_b2_suffix_mtp_test.py`(7) · `musa_wave_cdm13c_qsa_longctx_test.py`(7) · `musa_wave_cdm13d_sparse_cold16_test.py`(6) · `musa_wave_cdm14_gdn_splitv_test.py`(5)

#### 7.11.2 Wave CDM-11：GPU0 独立 `blk.40` 副引擎（`HERD_MUSA_B2_GPU0_DRAFT`）

**设计**：在 GPU0 上另建一个只装 `blk.40` 的迷你 `Qwen4`（`Options.lo_=40, end_=-1, draft_=true`），使 `Engine::runs(il)` 只命中 `il==40`；`stage1(A)` 末尾经 BAR2 把 `hn(A)`（`hc_dim_` floats = 32 KiB）推给 GPU0，GPU1 立即开 `stage1(B)`，GPU0 并发跑 `draft(A)+stage0(A)`。

**真机踩到的 4 个硬雷（全部已修）**：
1. `native MMVQ requires non-null 4-byte aligned device pointers`：`mmq_` 只在 `for (il = 0; il < n_layer_; ++il)` 中分配，`lo_==hi_==40` 时 `mmq_==nullptr`，连带 `d_ids_/d_wts_/d_slots_` 全空 → `moe_card` 落回 `Engine::moe` → `native_mmvq` 拿空指针。修法：初始化时用 `dr0->dmalloc()` 补这三个缓冲（~85 KiB，由 `~Engine` 跟踪释放）。
2. **VMM 跨卡不可访问**：`k_codes/k_scales/v_codes/v_scales/idx_pool` 走 `cuMemMap + cuMemSetAccess(1 卡)`；跨卡 `cudaMemcpyAsync(D2D)` 直接读对端 VMM 地址会失败（且被 `catch(...)` 吞掉）。修法：`sync_blk40_kv_and_hn` 改为**各卡本地 `D2H → H2D` 经主机暂存**；只有普通 `dmalloc` 的 `hn_` 保留 UVA `D2D`。
3. `ahead_pos_` 行数漏拷（KV 上界要用 `max(pos_to, ahead_pos_+1)`，否则越界失效时须置 `ahead_pos_=-1`）。
4. `want_next_cur && !has_dr` 时 `ev_dr0` 邮箱竞争；退出 drain 时 `keep_gpu0` 必须先 `cudaStreamWaitEvent(st0, ev_dr0)`。

**真机裁决（`--lookup 0`，5 点扫描 `split=22/21/20/19/18`，890/890 token 与 `OFF` 逐 token 一致，全程零泄漏）**：

| 臂 | beat | `st1` | `wait_dr` | `b2_288_2` |
|---|---:|---:|---:|---:|
| `OFF s22` | **13.12–13.45 ms** | 11.16 ms | 1.68 ms | 127.17 tok/s |
| `ON s22` | 14.79 ms | 9.34 ms | 5.11 ms | — |
| `ON s21` | 14.30 ms | 9.82 ms | 4.11 ms | — |
| `ON s20` | 13.77 ms | 10.35 ms | 3.08 ms | — |
| `ON s19` | 13.21 ms | — | — | **127.57 tok/s** |
| `ON s18` | 13.61 ms | — | — | — |

**结论**：`OFF s22` 本来就已经是 97% 双卡满载平衡（双卡总功 25.47 ms vs 物理下界 12.74 ms，气泡仅 0.35 ms），`wait_dr` 那 1.68 ms 已被 GPU0 的 `stage0(22L)` 吃满。**因此 `HERD_MUSA_B2_GPU0_DRAFT` 保持 opt-in 默认 OFF**：它的价值是为将来的「GPU0 21L + dr」再平衡留出通路，而不是当下的净收益。

#### 7.11.3 Wave CDM-12 / 12B：`2×GR` 非对称分组 U4（攻破 `O-12`）

**GGUF 实测**：40 层 `hc_*` 全是 `Q8_0`；`blk.0.hc_ffn_down_inject` 四流幅值 `seg4_max=[0.40, 0.37, 0.53, 2.42]`（6.6×），旧 per-row U4 只有 6.40 dB（末 4 行 4.88 dB）。分非对称组后 SNR：

| 方案 | bit/wt | 带宽 | `hc_down` 正文 | `hc_up` |
|---|---:|---:|---:|---:|
| `asym_g64` | 4.5 | −43.8% | **18.67–20.15 dB** | **18.52–19.35 dB** |
| `asym_g128` | 4.25 | −46.9% | 16.95–18.98 dB | 16.99–18.23 dB |

末 4 行 `inject`（仅 1.5% 体积）保留 U8（30–37 dB）。

**真机 A/B（`--batch-mtp --lookup 0`, `split=22`，全程零泄漏）**：

| 臂 | `b2_288_1` | `b2_288_2` | `b2_1280` | `b2_2200` | `g1_288a` |
|---|---:|---:|---:|---:|---:|
| `OFF`（Q8_0） | 120.68 | 121.96 | 114.60 | 105.41 | — |
| `g64` | — | **+3.3%** | — | — | **+6.6%** |
| `g128` | — | **+4.5%** | — | — | **+5.2%** |

精度：`b2_288_1` 出现 **127/127 逐 token 精确**，`acc_pct` 稳定 **84–97.6%**（旧 per-row U4 是 25.5%）；净省 **183 MiB** 显存。

**为什么还慢 `+1.44 ms/beat`（关键，勿重犯）**：4-launch 的 `imma_gr_down_u4_asym_rN` 是 **`v=88/89`**（Q8_0 基线 `v=34/37`），2-CTA/MP ⇒ 单波上限 64 CTA，而 grid 是 `(17,4)=68 CTA` ⇒ 多出的 4 个 S8 tail CTA 起第二波尾浪。`HERD_MUSA_GR_U4_ASYM_FUSED2=1`（2-launch）实测**更慢**（`beat 17.84 vs 15.47 ms`）：68 CTA 各做 17× 冗余 `d_exp`/`r_io` DRAM 读。**故 `FUSED2` 默认 `0`（opt-in）**。

#### 7.11.4 Wave CDM-13C：稀疏 QSA 融合 prep + 64-key split（`b2_2200`）

- `HERD_MUSA_QSA_SPARSE_FUSED_PREP=1`（默认 ON）：稀疏层不再单发 `mixed_prep → idx_q_proj → head_norm_rope`，改走 1 次 `herd_imma_qsa_mixed_prep_rN`。
- `ov_musa_qsa_calc_splits` 的 `K=64` 步长统一（`HERD_MUSA_QSA_SPLIT_STEP`），使 `splits` 在 `1024..2048` 区间从 16 提到 20/24/28/32。
- **真机（128 beat 稳态，`st0_enq=121 µs`，Graph 满命中）**：`b2_2200` **`beat 16.142 → 15.757 ms`（−0.386 ms, +3.37%）**，`tps 107.51 → 111.13`；`b2_1280` 与 `b2_288_1` 的延迟差**收窄到 0.117 ms**（原来 1.04 ms）。

#### 7.11.5 Wave CDM-13A：`B=2` 0-VRAM `MTP + CPU SuffixDrafter` 混合多步投机

**实现**：`HERD_MUSA_B2_SUFFIX_MTP`（默认 ON）+ `HERD_MUSA_B2_SUFFIX_MIN_MATCH`（默认 3）+ `HERD_MUSA_B2_SUFFIX_MAX`（默认 4→`wlen<=4`）；`batch-copy-draft` 的 `SuffixDrafter` 在 MUSA 双卡 `split_` 路径上原本被短接，现于 `musa_sym_pp_bgen_mtp_tiktok` 按槽接回（CPU `<3 µs`，0 VRAM）；`musa_bgen_profile.hpp` 的 `wlen` 统计扩到 4 槽（`wlen[3]==0` 时仍输出 3 段旧格式）。

**真机 A/B（同二进制）**：

| 臂 | `b2_repeat`（重复续写） | `b2_288_1` | `b2_1280` | 精度 |
|---|---:|---:|---:|---|
| `--lookup 0` | 141.69 | 120.68 | 114.60 | — |
| `--lookup 3` + `SUFFIX_MTP=0` | 142.07 | 121.18 | 114.80 | 1280/1280 EXACT |
| `--lookup 3` + `SUFFIX_MTP=1` | **191.06 (+34.8%)** | 107.58 | 109.93 | 768/768 EXACT，`acc=99.47%`，`wlen=0/2/1/62` |

**结论与待办**：重复负载吃到全额红利，但普通文本因 `min_match=3` 产生 26% 伪匹配把 `wlen` 撑成 4（`beat 13.5→16.3 ms`），**常规文本倒退约 −11%**。下一步必须加**高阈值/EMA 自适应门控**（或 `min_match>=6` + suffix EMA），做到常规文本 0 倒退。另：`b2_2200` 在 `wlen=4` 下 slot 1 的 token 53 出现过 1 处差异（`4560 vs 12`），未裁决是 `R=4` 浮点微差还是 sparse QSA 的 `n=4` 边界问题。

#### 7.11.6 Wave CDM-13D：稀疏 selected 的连续冷 16-key 快路径 + `merge<4,2>` SMEM 悬崖

- `HERD_MUSA_QSA_SELECTED_COLD16`（默认 ON，fail-closed）：`ov_saw_regq_hottail_scan<Selected=true>` 在 16 个 key 严格连续且全部 `< sel_cold_end` 时改走 `Tile=16` + `ColdDp4a` 冷路径，否则退回 `HotTile=4`；复用 `s_is_last` 做 warp-ballot，0 新增 SMEM、`__all_sync` 原生。
- `ov_saw_selected_merge` 泛化为 `<Parts, Workers=Parts>`，`splits>=32` 时改发 `<4,2>` + **128T**（SMEM `3612 → ~2592 B`，重回 4-Cluster）。QA `musa_wave_cdm13d_sparse_cold16_test.py` **6/6 PASS**（16/16 变异体击杀、2 套异构 Golden 0 假阳）。

**侦察补充（重要，尚未实施）**：`idx_block=4`（不是 32）、`qsa_dense_limit=2051`、`qsa_top_blocks=512`、`idx_heads=4`、`idx_dim=128`；`b2_2200` 的 `nv≈550–588`，冷块命中率随 `ctx` 增大快速下降（8192 时约 25%）。因此「连续 16-key」只覆盖 `ctx≈2200` 的约 65%；**要覆盖 2K–32K 全长度，必须改成「4-key 原子冷块（`b*4+0..3`）按需收集 4 块拼 `Tile=16`」**。另外 `blk.40`（`il=40`）被 `q4_hot_tail_init` 排除，稀疏时走 `ov_saw_selected`，也要同步升级才能吃回其 `+0.30 ms/beat`。

#### 7.11.7 Wave CDM-14：30L GDN Split-V `FIXED_ROWS=2` + `s_args` 参数停放

- `leap_q4_gdn_fp16_splitv_scaled_musa_kernel` 增加第 4 模板参数 `int FIXED_ROWS = 0`（`static_assert` 仅 0/2）：`rows==2` 走 `FIXED_ROWS=2` + `#pragma unroll 1`，其余 `rows∈{1,3,4}` 保持动态。
- 新增只读 `__shared__ s_args`（≈144 B，`tid==0` 写入 + 一次 convergent `__syncthreads()`，循环内 `const volatile auto& sa = s_args` 阻断 LICM 把指针保活成 VGPR）；静态 SMEM `<2,512>=1680 B` / `<4,256>=1424 B`，仍远低于 3072 B。
- 数学不变量：`ss_out` 必须对**未门控**的 `o_val` 求平方和，再乘 `o_norm * dev_output_gate(z)`。
- `HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV`（fail-closed），`HERD_MUSA_GDN_VSPLIT_WO` **仍默认 0**（未上机证明前不动生产路径）。
- QA `musa_wave_cdm14_gdn_splitv_test.py` **5/5 PASS**（18/18 变异体、44 行 CCT 数值等价、7 组反例证伪）。

#### 7.11.8 Wave CDM-12C 侦察：`mp_21` 两枚 SDK 软件展开陷阱（下一波最大杠杆）

1. **有符号 `__dp4a(int,int,int)` 不是硬件指令**：`/usr/local/musa/include/mp_ext_61_intrinsics.hpp:32-72` 显示 `mp_21` 上只有无符号 `__dp4a(unsigned,unsigned,unsigned) → __musa_dot8_u32` 是 1 条硬件指令；有符号版本被展开成「逐字节移位+符号扩展装入两个 `int4`（8 VGPR + ~16 条标量指令）+ `__musa_dot8_s32`」。
2. **`__low2float/__high2float` 是纯软件**：`musa_fp16.hpp:903-966` 的 `__internal_half2float` 带 3 层 `if/else` + `do{...}while(msb==0)` 规格化循环（文件内自带 `// FIXME. ptx implementation.`）。
   > **⚠️ 本条已被证伪（2026-12-14 晚，见 §7.12.3）**：`/usr/local/musa/include/musa_fp16.h:62` 强制 `#define __MUSA_USE_NEW_FP16__`，实际走 `musa_fp16_mtgpu.h:1068` 的 `_Float16` 强转。`mcc 4.3.0` 真实 MIR 显示 `__half2float` / `_Float16→float` **逐字节相同**（`MOV_DST0_FH`），`__low2float+__high2float` 15 MIs、`__half22float2` 19 MIs、`__float2half_rn` 单条 `FMUL_DST0_LO_HFF`——**没有软件 do-while**。真正仍是软件展开的是 **`__hfma2`**（拆成 2×`FMA_DST0_HHHH` + 2×`IZEXT_U32_U16`）与**标准数学库**（`powf`/`rsqrtf`/`expf`/`logf`，见 §7.12.1）。`imma_gr_u4_asym` 的 `v=88/89` 已由 CDM-12C 的无符号 `__dp4a` 压到 `49–55`（§7.11.3），**不是 half 转换造成的**。

这两点直接解释了 `imma_gr_u4_asym` 的 `v=88/89` 与代码膨胀 3.4×。**修复蓝图**（尚未实施）：
- 改用无符号 `__dp4a(u32,u32,u32)` + 静态 `bias_off`（把 `128·Σs_g·Σu_i` 预算成每行/每段的 FP32 常数，终结时减一次），从而 0 `wsum` 循环；
- 用 `_Float16` 原生强转（`musa_fp16_mtgpu.h:1068`）或无分支位运算 `h & 0x8000u → sign` / `(em + 0x1c000u) << 13` 的解码，去掉 do-while；
- 顺带排查 `imma_repack.hip:526`、`grouped.hip:40` 等同样使用有符号 `__dp4a` 的位置。

#### 7.11.9 Wave CDM-15 侦察：`b2_288` 与 `b2_2200` 剩余三大热点（尚未实施）

- **稀疏 QSA `q4_qsa_topk`**（上游 `qwen4.cu:605-705`）：Grid 只有 `rows=2`（93.75% MP 空转）、`__shared__` 需要 3080 B（踩穿 3072 悬崖）、4-pass 8-bit radix 的 `atomicAdd(&hist[])`、`tid==0` 串行 1536 步 + 13 次 `__syncthreads`。方案：4-bit warp-ballot 直方图（`s_whist[8][16]`=256 B，0 原子）+ `__shfl_xor` 4 步定桶 + 8-warp 并行前缀和，SMEM 降到 2336 B，预计 `b2_2200 −0.30..0.45 ms/beat`。`score` 核可 `rows=2` 一次读 `idx_pool` 服务两行（读流量减半）。
- **`DRW2`（`blk.40` 草稿）**：`block_rows(1)` 与随后的 `block_attend(1)` 各读一遍 `wk/wv/idx_k_proj`（2.25 MiB U8）+ 5–7 次 launch；方案是复用 `herd_imma_qsa_mixed_prep_rN<R=2>`（`ri=0` 写 `pos_keep`、`ri=1` 写 `pos_next`）一次完成，只对 row1 跑 `q4apply` 与 `q4project_out`，预计 `b2_288 −40..70 µs`、`b2_2200 −200..320 µs`。
- **30L GDN `proj_conv`**：`grid = nb_wqkv + 1 = 193 CTA`，为 `ba`（128 KiB）多起 1 个孤立 CTA ⇒ 第 7 波 31 MP 空转；把 `ba` 摊进 `blk 0..63` 可精确回到 192 CTA（6 满波）。另有 60 次 `grid=2` 的 `fast_quant`（`K=2048`/`K=4096`）可 1-pass 寄存器化消除二遍 DRAM 读。
- **U3 专家**：`HERD_MUSA_U3_EXPERTS=1` 早前实测 `b2_1280 +5.18%`，但 U3 `dedup` 核在 `v=67–82`（1-Cluster）导致 `g1 −8.1%`；压到 `<=64` 即可解锁。

#### 7.11.10 本轮改动的「非功能」修复与工程账本

- **`CMakeLists.txt` 缺少 `enable_language(CUDA)`**：`HERD_MUSA_BUILD` 块里建 `herd_musa_runtime_shims`（含 `musa_gemm_fallback.cu`）时，根作用域还没启用 CUDA，导致 `build/musa-mp21` 一旦触发 `cmake --regenerate-during-build` 就报 `CMAKE_CUDA_COMPILE_OBJECT` / `_CMAKE_CUDA_WHOLE_FLAG` 未定义。修复：在 MUSA 块内补 `enable_language(CUDA)`（与 HIP 块对称）。**这是本轮唯一的上层构建修复，务必保留。**
- `seams.cpp` 按 5 段抽成独立 helper（`musa_upload_as_sym_tp2` / `sym_tp2_draft_many_pair` / `sym_tp2_window_pair` / `musa_engine_open` / `musa_engine_load`），让 8 个历史静态审计测试无需改动即恢复契约。
- 远端 `build/musa-mp21` 编译必须带 `LD_LIBRARY_PATH=/tmp/herd_musa_xml2:...:/usr/local/musa/lib`（`musa-nvcc` 要调 `mcc`）。
- ELF `.note` 审计口径（`mp_21`）：`objcopy --dump-section .note=…` + msgpack 解码 `mtgpu.kernels`，字段是 `.temp_reg_count` / `.shared_memory_size` / `.private_memory_size` / `.global_atomic_count`（不是 `.vgpr_count`）。**不要再用 `llvm-readobj --notes` 猜 YAML。**

#### 7.11.11 当前测试态（如实记录，含未绿项）

**已绿**：`verify_modules.py` **21/21**；`upstream` **0 脏行**；`cdm10b`(9) · `cdm11`(11) · `cdm12`(6) · `cdm12b`(4) · `cdm13a`(7) · `cdm13c`(7) · `cdm13d`(6) · `cdm14`(5) · `m4a`(4/4) · `m10q2`(11) · `l3b`(5) · `m1b_o13`(15) · `m4c`(4) · `m10f`(6) · `m3_o13b`(6) · `cdm9g`(4/4) · `o3split_coldhot`(6)。

**未绿（1 个，仅静态审计口径未对齐，非源码缺陷）**：`features/leapquant-v3/tests/musa_wave_m10q3_gdn_vsplit_wo_scale_test.py` 9 项中 1 项 `test_r5_all_30_adversarial_mutants_killed_by_exact_rule_id` 有 2 处失败：
1. live 检查仍报 `R1_SS_INDEX`（`sa.sub_v` / `sa.ss_out` 经 `s_args` 停放后，测试的 `sub_v * 2` 与 `sub_v` 索引正则尚未覆盖 `sa.` 前缀的全部形态）；
2. 变异体 `M06_R1_SMEM_BLOAT_V4` 逃逸（SMEM 预算从 1344 抬到 1560 后，该变异体注入的膨胀量不足）。
两项都在测试侧，修法是继续放宽/改写正则与变异体膨胀量；**源码与真机行为无问题**。

#### 7.11.12 移交：建议的下一步顺序（按杠杆从大到小）

1. **CDM-12C（最大杠杆，0-ULP 前提）**：按 §7.11.8 换无符号 `__dp4a` + `bias_off` + `_Float16`/无分支解码，把 `imma_gr_u4_asym` 的 `down/up` 从 `v=88/89` 砸到 `<=48..64`。预期同时消掉 `+1.44 ms` 亏损并兑现 `−43~46%` GR 带宽，`b2_288` 目标 `+2.5%~4.2%`，并保住 `−183 MiB`。
2. **CDM-15B（`b2_2200` 治本）**：`q4_qsa_topk` 0-atomic 重写（SMEM 2336 B）+ `score` 双行共享读 + `idx_q_proj` 塞进 `mixed_prep` 的 `ROLE=0`；并把 CDM-13D 的「连续 16-key」升级为「4-key 原子块拼 16」，同时覆盖 `blk.40`（`ov_saw_selected`）。
3. **CDM-13A 门控**：给 `SuffixDrafter` 加高阈值/EMA，把普通文本的 `−11%` 拉回 0，重复负载保留 `+34.8%`。
4. **CDM-15C**：30L GDN `proj_conv` `193→192 CTA` + `fast_quant` 1-pass；顺带同二进制快测 `HERD_MUSA_MOE_DOWN_PREQUANT=2`、`MOE_R2_LAYOUT=both`、`MOE_DOWN_COMBINE=1`。
5. **CDM-15D**：U3 `dedup` 压 `<=64 VGPR` 后开 `HERD_MUSA_U3_EXPERTS=main`（`b2_1280` 已有 `+5.18%` 的旧证据）。
6. 全部完成后重扫 `--layer-split` 与 `HERD_MUSA_B2_GPU0_DRAFT`（`dr` 若降到 `~1.2 ms`，`split=21` 的 GPU0 21L+dr 与 GPU1 19L+lm 可能重新对齐）。

#### 7.11.13 铁律补充（本轮新增，勿再犯）

1. **`mp_21` 上禁止有符号 `__dp4a`**（除非确证编译器已内联为 `__musa_dot8_s32`）；默认写 `uint32_t`。
2. **`mp_21` 上禁止依赖 `__low2float/__high2float`**；用 `_Float16` 强转或无分支位解码。
3. **MUSA `-Werror` 严格**：`std::vector<float> v(size_t(n))` 会被解析成「函数声明」（most vexing parse），必须写 `static_cast<size_t>(n)`；`most vexing parse` 与 `std::min<int64_t>` 类型不匹配是本轮最常踩的两个编译坑。
4. **VMM 分配（`cuMemMap`+`cuMemSetAccess(1)）禁止跨卡直接 D2D**；跨卡一律走 `D2H→H2D` 或先在分配时显式给双卡访问。
5. **不要给 `Engine::open/load` 之外的前向入口漏钩**：Prompt 预填走 `Engine::read()`，`--tokens` 走 `Engine::eval()`，两条都要在 `sym_tp2` 路径上锁步。
6. **`blk.40` 的 `mn` 特殊**：`q4_hot_tail_init` 跳过所有 `il >= n_layer_`，因此 `blk.40` 永远走冷 SAW4/`ov_saw_selected`，改 `hot_tail` 不影响它。

---

### 7.12 本轮（2026-12-14 晚）Wave X1 落盘、`mp_21` 三条硬件定律与单卡 `DP=2` 翻案

> 本节只记录**真机实证 + MIR 反汇编 + 本地全绿回归**。所有数字均可用文中命令复现；未跑过的项一律标注「未实测」。

#### 7.12.1 三条 `mp_21` 实证硬件定律（记入 OPEN 表 `O-23`，**不进 CLOSED-FALSIFIED**）

这三条是**硬件/编译器观测**（可复现的 MIR 与微秒数），不是代数证明，按 §6.4 的准入铁律不得写入 CLOSED-FALSIFIED 表。

**`CF-06`：`mp_21` 没有寄存器级 warp shuffle，`__shfl_*` 一律是「集群互斥锁 + 隐式 LMEM」。**
- MIR 实锤（`llc -march=mtgpu -mcpu=mp_21 -O3 -stop-after=prologepilog`）：`__shfl_xor_sync` 与 `__shfl_down_sync` 展开**完全相同**：
  `MUTEX_LOCK_CLUSTER → [BIT_LUT_XOR] → LM_STORE_B32 → LM_LOAD_B32 → MUTEX_REL_CLUSTER`，各 **22 MIs / 532 B 隐式 SMEM**（20 B 基线 + 512 B 池）。
- 影响面：6 个热核文件共 **1,193 处 `__shfl_*`**（`imma_u4_experts` 418、`imma_repack` 404、`gdn_leap` 138、`imma_gr_u4_asym` 130、`attention_overhaul` 83、`saw4` 20）。每处都是一次集群互斥，且 512 B 隐式 SMEM 把 `3 KiB` 4-Cluster 悬崖的实际可用预算从 `~2,500 B` 压到 `~2,000 B`。
- 真机微基准（`/tmp/probe_x/hw_probe{,2}`，256T×128CTA）：
  - 通用 32-lane 规约 ×100：`394.01 µs → 90.66 µs`（**4.35×**）
  - GDN 4-lane 规约（32×512T）×100：`72.85 µs → 35.70 µs`（**2.04×**）
  - QSA `ctx=1280` 单层 80 CTA：`197.43 µs → 115.69 µs`（**1.71×**，`P5B` 无 shuffle 版）

**`CF-07`：`__ballot_sync` / `__all_sync` / `__any_sync` 编译成 16–256 BB 的串行分支树。**
- MIR 实锤：`__ballot_sync` 展开为 `bb.0..bb.16+` 的 `MTGPU_BRANCH_CC` 链；`__all_sync` 另带 `bb.5.Flow255 / bb.8.Flow254` 回边循环。**没有对应硬件指令**。
- 真机后果（100% 二分实锤）：`a2af15d8` 上 `b2_2200` `beat 15.9 → 31.28 ms`（**2.02×**）、`43.36 tok/s`；`HERD_MUSA_QSA_FAST_TOPK=0` 立刻回到 `beat 16.77 ms`。归因：`q4_qsa_topk_musa_kernel` 每 pass 5 次 `__ballot_sync` × 8 pass × `per`，**20 层 QSA + `blk.40` 每拍合计 120+ 次**。
- 仍残余 **5 处现役炸弹**：`imma_repack.hip:12252,12392,12421,12457`（`imma_qsa_mixed_prep_rN_kernel` 的 `isfinite` 守卫）× 10L QSA；`attention_overhaul.hip:2446`（稀疏 `Cold16Fast` 的 `__all_sync`）。

**`CF-08`：标准数学库在 `mp_21` 上是巨型软件展开；原生 SFU 是单指令。**
- MIR 实锤：`powf` **381 MIs / 53 BBs / 14 VGPR / 70 SREG**；`rsqrtf` 45 MIs / 7 BBs；`logf` 65 MIs；`expf` 34 MIs；`__expf` 27 MIs；`a/b` 与 `__fdividef` 同为 27 MIs（**`__fdividef` 不提速**）。
- 原生替代（单指令）：`__musa_exp2_f`（`EXP2_FF`）、`__musa_rsqrt_rn_f`（`RSQ_FF`）、`__musa_sqrt_f`（`SQRT_FF`）、`__musa_fast_log_f`（`LOG2F_FF`）、`__musa_rcp_rn_f`（`RCP_FF`）、`__musa_tanh_f`（`TANH_FF`，`__clang_musa_math.h:771` 只对 `310/320` 打开，漏了 `mp_21`）。
- 真机微基准（128 CTA×256T）：`pow 45.70→15.40 µs`（**2.97×**）、`log 39.44→13.94 µs`（**2.83×**）、`rsqrt 27.28→15.98 µs`（**1.71×**）、`exp 22.17→16.44 µs`（**1.35×**）。
- 设备侧开关真相（本机 `mcc --offload-arch=mp_21 -E` 实测）：**device pass 里 `__MUSA_ARCH__ == 210` 已定义**；host pass 未定义。因此**内建选择必须用 `__MUSA_ARCH__` 判定，不能用 `__MUSA_BUILD__`**（后者只由 cmake 命令行 `-D__MUSA_BUILD__=1` 提供，两个 pass 都真）。`herd_musa_fast_math.cuh` 已按此实现。

#### 7.12.2 精确 Roofline vs 实测（含对 §7.7 的纠偏）

`Swift-Qwen4-35B-A3B-UD-Q4_K_XL`（912 张量，`split=22`），`407.75 GB/s/卡`、双卡 `815.5 GB/s`：

| 分段 | 精确流量 | Roofline | 实测 | 差距 | 实效带宽 |
|---|---:|---:|---:|---:|---:|
| GPU0 `st0`（22L） | `1,234.81 MB` | `3.03 ms` | `13.38–13.49 ms` | **4.42×** | `92.3 GB/s`（**22.6%**） |
| GPU1 `st1`（18L+out） | `1,192.32 MB` | `2.92 ms` | `11.78–11.96 ms` | **4.03×** | `101.3 GB/s`（**24.8%**） |
| GPU1 `dr`（`blk.40`,`M=1`,`dr=131k`） | `172.24 MB` | `0.42 ms` | `1.67 ms` | **3.96×** | `103.0 GB/s`（**25.3%**） |

全范式理论上限（`B=2, ctx=288, acc=0.70`）：

| 范式 | `B=2` 上限 | 说明 |
|---|---:|---|
| `PP=2` NoDraft（现格式） | `417.4 tok/s` | — |
| `PP=2` 1-MTP（现格式） | **`522.0 tok/s`** | 实测 `118–125` = **23.4%** |
| `TP+EP=2` 1-MTP | `561.3 tok/s` | **纠偏 §7.7 的 `639.9`**：未计 MoE 随 `M` 线性翻倍、两卡重复 `80×GR`+`40×Router`（+403 MB）与 BAR2 开销；真实仅比 `PP=2` 高 **+7.5%** |
| 压缩 `DP=2` 1-MTP | **`701.3 tok/s`** | U3 专家 + U4_asym GR + FP8 GDN 免 snap |
| 压缩 `DP=2` Spec4 | **`742.7 tok/s`** | `wlen=4`，实测约为其 **16.4%**（`6.1×`） |
| `B=8` 压缩 `DP=2` 1-MTP | `1,327.5 tok/s` | 实测 `228–240` |

**结论**：4×–6× 的差距**不是并行范式选错**（换 `TP+EP=2` 只值 +7.5%），而是 `CF-06/07/08` 三条核内税 + 736 核/拍的微核发射墙 + `wlen=2` 步长。

#### 7.12.3 已证伪的「伪方向」（本轮真机/编译实测，勿再投入）

1. **`__half2float`/`__low2float` 软件循环论** —— 证伪，见 §7.11.8 更正框。`__hfma2` 仍是 2× 标量。
2. **PDL（`MU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC` / `LAUNCH_ORDER` / `muGraphAddDependencies_v2` / `muLaunchKernelEx`）**：驱动 `rc=0` 全部接受，但 200 节点 Graph `577.80 → 577.97 µs`（**1.00×**），40×16CTA 负载 `1633.62 → 1633.61 µs`（**1.00×**）。**空操作**。
3. **SLC 持久化窗口**：`MaxPersistingL2CacheSize=0`、`MaxAccessPolicyWindowSize=0`；`muLimitPersistingL2CacheSize(1MB)` → `rc=215 (limit not supported)`；`muStreamSetAttribute(PERSISTING)` → `rc=1`。热/冷交替 `80.28` vs `78.55 µs`。**不可用**。
4. **编译器玄学开关**：`--mtgpu-enable-cse=true` 总代码 `-0.38%`（`gdn_leap`，且 14 核 VGPR +1 风险）/ `saw4` `-0.01%`；`--mtgpu-high-latency-scheduling`、`--mtgpu-enable-sync-use-barrier`、`--mtgpu-enable-const-ld-L1-persist`、`-ffast-math`/`--mtgpu-fastmath`/`-ffp-contract=fast -fno-math-errno` 对 `expf`/`div`/`sqrtf` **0 字节变化**。根因：这些路径由 `libdevice.bc` 前端展开，不走后端开关。
5. **`__ldcs`/`__ldcg`/`__builtin_nontemporal_load`**：`mp_ext_32_intrinsics.h` 只声明不实现（`lld: undefined symbol`）；普通 `*p` / `__ldg` / `nontemporal` 生成 **128 B 逐字节相同**的 `LD_B128...`。`volatile` 会插入 `DMA_CFI_FLUSHINV_SLC_NEW_ALLOC`，**严禁用于权重**。
6. **全层 Persistent Megakernel**：`atomicAdd` 即使死分支也触发 `3.35–3.65×` 退化；1-CTA/MP 不满足 Little's Law（`I_MP,min ≈ 6.4 KiB`，单 CTA 2-deep `uint4` 仅 `2.5–4.0 KiB`）；软件树屏障 `19.35/36.64 µs` 远慢于 Graph 发射 `4.03 µs`。**净负**。
7. **主 `lm_head` 2-stage 粗精排**：现核已达 `392 GB/s`（96% 峰值，`0.51 ms` = beat 的 3.8%），极限仅省 `0.31–0.35 ms`（+2.4–2.7%）。**优先级低**。

#### 7.12.4 单卡 `DP=2` 假 OOM 翻案（真机，`MUSA_VISIBLE_DEVICES=0`）

- **成功臂**（`--no-draft --batch 0 --prompt-batch 256 --stage-mib 1 --window 1 --max-context 4096 --kv q8_0`，`HERD_MUSA_U4_RESERVE_MIB=512 HERD_MUSA_U3_EXPERTS=1 HERD_MUSA_GR_U4_ASYM=g128 HERD_MUSA_U3_WQKV=1`）：
  `packed 40 U3_g256 + 0 U4 + 0 native / 40 layers × 256 experts (12,002 MiB exp_, zero duplicate; dev=0, real free=808 MiB)`；load `52.4 s`；`10240/10240` 专家全驻留；`prompt 288 = 185.5 tok/s`、`64 generated = 50.5 tok/s`；结束 `701 MiB` free；`rc=0`；`0 of 304 prompt tokens were not read again`。**即 `DP=2` NoDraft ≈ `101 tok/s` 的物料已就位。**
- **失败臂（41L 含 `blk.40`）**：`12,302 MiB need vs 10,338 MiB budget, 2400 MiB reserve` → 回退 `5867/10496` 专家、`12.9 tok/s`。
- **根因（源码实锤）**：`features/grouped-moe/src/seams.cpp:2063-2075` 硬编码 `int default_res = 2400;`，且解析门槛是 **`if (parsed >= 512)`**——**低于 512 的值（如 `384`）被静默忽略**并回落到 `2400`。这就是 §7.8 探针 D2「差 65 MiB」的全部原因。
- **可合法抠出的显存（均已落地或一行开关）**：`GR_U4_ASYM=g64/g128` `−181/−190 MiB`；`--stage-mib 1` `−126 MiB`（`ensure_stage()` 在 `fill_expert_cache()` 之前分配的死内存）；`--window 1/2` `−132/−99 MiB`；`prompt-batch 128 + score_ 32 MiB + blk40_u4` `−80~95 MiB`。
- **档位结论**：40L 全 U3 余 `~857 MiB`（稳）；41L+`blk.40` 全 U3 余 `~486–570 MiB`（临界）；41L + 8 层改 `U2_g256` 余 `~1,254 MiB`（宽裕）。
- **注意**：`DP=2` 的定位是**异构/不等长双流解耦**（消灭 `PP=2` 锁步按 `max(T_A,T_B)` 拖慢快流），**不是**同长静态双流的 2× 跃迁；静态同长下仅 +4–5%（+ 字节压缩后与 `PP=2` 同量级提速）。

#### 7.12.5 Wave X1 落盘清单（本地全绿；远端 object 已编但**未重链**）

| 文件 | 改动 | 本地门禁 |
|---|---|---|
| `features/musa-compat/include/herd_musa_fast_math.cuh`（新） | `namespace herd::musa_math`：`exp2f_fast/expf_fast/rsqrtf_fast/sqrtf_fast/logf_fast/rcpf_fast/sigmoidf_fast/softplusf_fast/pow_pos_int_fast`；device 用 `__MUSA_ARCH__` 判原生 SFU，host/非 MUSA 走标准库；`pow_pos_int_fast` 保 `j==0→1.0f`、`base<=0→0.0f`；`softplusf_fast` 保 `x>20→x` | 宿主机 `g++ -std=c++20 -Wall -Wextra -Werror` `FAST_MATH_SMOKE_PASS`（`j=0..127` RoPE 相对误差 `<1e-4`、`base<=0`/NaN 零污染） |
| `features/turboquant-kv/src/saw4.hip` | `q4_prep_5in1_body` 3× `powf`→`pow_pos_int_fast`、3× `1/sqrtf`/`rsqrtf`→`rsqrtf_fast`；`q4_qsa_score_r1/r2` 用编译期 `0.08838834764831845f` / `__musa_rsqrt_rn_f` | `musa_wave_cdm15b` 7/7、`cdm13d` 6/6 |
| 同上（`q4_qsa_topk_musa_kernel`） | **0-Ballot 重写**：`union{struct{uint8_t digits[256]; int whist[8][16];} hist; struct{int a[256],b[256];} scan;}`，每 pass 写 `digits[tid]` + 2×`__syncthreads`，`lane<16` 扫本 wave 32 个字节计数；SMEM 仍 `2,120 B`、0 atomic、0 ballot | 2500 B 预算内；`cdm15b` 7/7（含 256-fiber 仿真 12 Score + 12 TopK bit-exact） |
| `features/turboquant-kv/src/attention_overhaul.hip` | 新增 DRY `ov_saw_expf`（MUSA→`expf_fast`），替换 6 处在线 softmax/merge 的 `expf`，保留 `peak == -INFINITY` 守卫 | `cdm13d` 6/6 |
| `features/leapquant-v3/src/gdn_leap.hip` | `dev_sigmoid` 保名改原生；非 `EXACT_SQRT` 的 `rsqrtf`/`alpha` `softplus*expf` 走 SFU；**`FIXED_ROWS` 扩到 `{1,2,3,4}`**（`static_assert` 同步放宽到 `1..4`）；`splitv_scaled` 的 `FIXED_ROWS==0||2` **未动** | `n12a` 6/6（1 skip）、`cdm14` 5/5、`m10q3` 9/9、`cdm9a`/`n1b`/`l5`/`l4c`/`k_gdn_mega`/`m1_o07`/`m5b` 全 PASS |
| `features/grouped-moe/src/imma_repack.hip` | `qsa_rope_sincos` 去 381-MI `powf`（保 `__forceinline__ float2` 值返回）；GR `prep/up/finish` 与 `prequant_gdn_conv_r2` 走 SFU；**新增 `imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<R>`**（`R∈{3,4}`,`__launch_bounds__(256,4)`,`sizeof(sm)==2048 B`,`kStride=128,kPasses=4`,0 atomic,0 `__shfl_down`,LPT piggyback `ba`,稀疏 `snaps` 压缩槽）并接进 `imma_mixed2_gdn_conv_gates_rN` 的 `rows==3/4` 分支 | `cdm10a` 4/4、`cdm15c_gdn192` 6/6、`m10v` 8/8、`cdm9g` 4/4；`cdm9e` 3/5（2 项为 CDM-15C `193→192` 预存钉） |
| 测试 | 新增 `musa_wave_x1_sfu_fastmath_test.py`（4/4，15/15 mutants）、`musa_wave_x1_gdn_sfu_r34_test.py`（3/3，15/15 mutants，C++20 0-ULP oracle `X1_GDN_R34_ORACLE_PASS`）；改 `musa_wave_n12a_gdn_fp16_liveness_test.py:583`（`rows <= 2` → `rows <= 4`） | 全绿 |

**远端状态（必须知道）**：4 个 object 已重编（`saw4.hip.o` 21:33、`attention_overhaul.hip.o` 21:34、`gdn_leap.cu.o` 21:34、`decode.cu.o` 21:35），但 **`upstream/strata-poly` 仍是 `a2af15d8`（16:50）未重链**——构建在 `iq_kernels.cu`（18 min 单 TU）阶段被中断。`/tmp/probe_x/` 仍留 `hw_probe{,2}{,.cu}`、`run_*.py`、`dp1_*.err`、`ballot_mir.*`，收尾时清理。

**ELF 实测（新编 object）**：
- `decode.cu.o`：`prequant_gdn_conv_rN<3>` **`v=43`**、`<4>` **`v=47`**（均 `sm=2580 B, priv=0, atom=0`）；`gr_prep_norm_quant` `39–45`、`gr_up_gate_mean_128cta` `20–31`（与改前一致）；`imma_qsa_mixed_prep_rN` `52–88`（**未变**，说明 `powf` 只减指令数、不压 VGPR）。
- `gdn_leap.cu.o`：`head32_512<false,true,false,2>` 仍 `121 VGPR / 2644 B / priv=0`；`<true,*,...>` 系列仍 `priv=68/76`（`USE_SEQS` 支线，非 `b2` 主路径）。
- `attention_overhaul.hip.o`：`ov_saw_skinny_window_hot<*,false,false>` 仍 `64`；**`ov_saw_selected_hot<true,true>` 由 `107 → 120 VGPR`**（`ColdDp4a` 实例化变体，需单独复核）。

#### 7.12.6 高危红旗与未决项

1. **`a2af15d8` 的 `b2_2200` 2.02× 回归**：`def beat=31,282 µs / st0=29,325 / st1=28,009 / dr=4,511` vs `FAST_TOPK=0 beat=16,768 µs / st0=17,066 / st1=15,488 / dr=1,979`。已在本地用 0-Ballot SMEM 直方图重写，**待真机确认清零**。
2. **残余 5 处 `__ballot_sync`**（§7.12.1 `CF-07`）：`imma_repack` 4 处、`attention_overhaul` 1 处，每拍在 10 层 QSA 上各一次 → 这是 `g1`/`b2` 共同税。
3. **`ov_saw_selected_hot<true,true>` VGPR 107→120**：`ColdDp4a` 模板变体在本次改动后跨过 64 悬崖之上的次档，需 ELF 复查是否影响 `b2_2200` 稀疏路径。
4. **`iq_kernels.cu` 构建墙**：单 TU 18 min，且**并发两个 ninja 会各自重跑同一 TU**（本轮实测：`1225660` 与 `1231051` 两个 `clang-14` 各占 99% CPU 跑同一 `iq_kernels_*.cu`）。改全局 header 会触发它重编——这是本轮把 10 分钟工作拖成 40 分钟的直接原因。

#### 7.12.7 下一步顺序（按杠杆从大到小）

1. **收尾 Wave X1**：远端补 `cmake --build`（**只允许一个 ninja**）→ 审计 `saw4.hip.o`（`q4_prep_5in1_window` 的 VGPR/SREG 应从 `147` 下降）→ 双卡真机 A/B（`b2_288 / b2_1280 / b2_2200 / b4_mix / g1_doc288a`，并确认 `b2_2200` 回归清零）。
2. **Wave X2（核微架构，最大单点杠杆）**：按 ROI 清剿 1,193 处 `__shfl_*` + 5 处 ballot：
   `attention_overhaul` 冷热 softmax/merge（探针已证 `1.71×`）→ `gdn_leap` `head32_512` 的 4-lane/32-lane（`2.04×`）→ `imma_repack`/`imma_u4_experts` 的 4-lane 归约（`2.04×`，但调用点最多）→ `saw4` 的 WHT 蝶形（可用 SMEM 原地蝶形，消 8 步互斥）。
   收益侧写：每核腾出 512 B 后，`2,500 B` 预算等效抬到 `~3,000 B`，可回收此前被迫降档的核。
3. **Wave X3（破 `wlen=2`，0-KL）**：`--draft-vocab` 已实测（下表）；叠加 `blk.40` Top-4 路由 + U3/U2 专家把 `dr` 压到 `~0.6–0.7 ms`；把前 65,536 行 `IQ4_NL token_embd`（`72 MiB`）常驻 GPU1 + 1-CTA 设备端查表核 → **零 Host 同步单 Graph `DRFT_2/3`**，对接 Wave X1 的 `R=3/4` GDN 核。

   | `--draft-vocab` | `dr` | `acc` | 输出一致性 |
   |---|---:|---:|---|
   | `131072` | `1,668.35 µs` | `73.59%` | REF |
   | `65536` | `1,495.67 µs` | `73.59%` | `eq=[True,True]` |
   | `49152` | `1,453.09 µs` | `73.59%` | `eq=[True,True]` |
   | `32768` | `1,404.56 µs` | `73.59%` | `eq=[True,True]` |

4. **Wave X4（流量减半）**：GDN state per-row INT8 + 零拷贝 ping-pong（`103 → 37 MB/beat`，`−64%`，消 snap 写与 miss D2D）；原生 FP16 / 未旋转 Q8_0 的 **0-shfl 1-pass FlashDecoding**（`1.71×`，双卡空闲 8.2 GiB 足够：5L×2 KV head FP16 KV 仅 `2 KiB/tok/L`）；U3 `dedup` 压 `<=64 VGPR` 后开 `DP=2`。

#### 7.12.8 铁律补充（本轮新增，勿再犯）

1. **禁止为省事改全局 header**（`herd_musa_postwrap.h` 等 `-include` 级头）：会触发 `iq_kernels.cu` 的 18 min 全量重编。新工具头**只在需要的 `.hip` 内 `#include`**。
2. **并发构建只允许一个 ninja**：重复 `cmake --build` 会争抢同一 `iq_kernels.cu` 临时源并各自跑满 18 min（本轮实测两进程各 99% CPU）。
3. **`mp_21` 上 `__shfl_*` 一律按「mutex + 512 B LMEM」计价**；热核规约默认写 SMEM 树，不写 shuffle。SMEM 预算因此可按 `+512 B/核` 回收。
4. **热核禁止 `__ballot_sync`/`__all_sync`/`__any_sync`**（16–256 BB 串行树）；守卫用 SMEM 字节直方图或标量 `isfinite` 累加。
5. **设备侧内建判据用 `__MUSA_ARCH__`**（device pass 实测 `=210`），不要用 `__MUSA_BUILD__`（host pass 也真，会把内建带进主机路径）。
6. **`HERD_MUSA_U4_RESERVE_MIB` 硬下限 512 MiB**：低于 512 静默忽略并回落 2400；单卡 `DP=2` 实验别再用 `384`。
7. **有符号 `__dp4a` 仍然禁止**（§7.11.13 第 1 条）；本轮复查 `prefill.hip:217,233,235` 与 `grouped.hip:40` 仍为有符号，属 MUSA prefill 路径，尚未修。

#### 7.12.9 当前测试态（如实记录）

**A. 主循环在最后一次源码改动之后亲自重跑（可直接作为证据）**
- `tools/verify_modules.py` → **21/21 PASS**
- `musa_wave_x1_sfu_fastmath_test.py` → **4/4 OK**（内含 **15** 个 mutant 条目；方法名遗留写 `14`）
- `musa_wave_x1_gdn_sfu_r34_test.py` → **3/3 OK**（**15** 个 mutant 条目 + `g++ -std=c++20 -O2 -Wall -Wextra -Werror` 的 0-ULP oracle `X1_GDN_R34_ORACLE_PASS`）
- `musa_wave_n12a_gdn_fp16_liveness_test.py` → **6/6 OK（1 skip：无 source-matched ELF JSON）**
- `musa_wave_m10q3_gdn_vsplit_wo_scale_test.py` → **9/9 OK**（§7.11.11 记的未绿项可关闭）
- `musa_wave_cdm15b_qsa_topk_cold16_test.py` → **7/7 OK**（含 256-fiber GPU 仿真 12 Score + 12 TopK bit-exact）
- `musa_wave_cdm13d_sparse_cold16_test.py` → **6/6 OK**
- `git -C third_party/upstream status --porcelain` → **0 行**

**B. 由切片 worker 在其自身改动后跑过，主循环未重跑（记录为「worker 报告」，非主循环复核）**
- `musa_wave_cdm10a_gdn_conv_inline_test.py` 4/4、`musa_wave_cdm15c_gdn_192cta_eh1pass_test.py` 6/6、`musa_wave_m10v_final_defaults_and_zero_lmem_test.py` 8/8、`musa_wave_cdm9g_gr_fuse_finish_test.py` 4/4（`devops-x1-repack`）
- `musa_wave_cdm14_gdn_splitv_test.py` 5/5、`musa_wave_cdm9a_gdn_zero_priv_test.py`、`musa_wave_n1b_gdn_seqs4_exact_sqrt_test.py`、`musa_wave_l5_gdn_64cta_test.py`、`musa_wave_l4c_gdn_split_test.py`、`musa_wave_k_gdn_mega_test.py`、`musa_wave_m1_o07_gdn_conv_epilogue_test.py`、`musa_wave_m5b_gdn_1pass_and_inline_route_test.py`（`devops-x1-gdn`）

**C. 已知未绿（预存，与本轮改动无关）**
- `musa_wave_cdm9e_gdn_r2_and_l2norm_test.py` **3/5**——`test_r1b`/`test_r2b` 钉死 CDM-15C 的 `193→192 CTA` LPT piggyback 前形态，属测试侧口径，未修。

**D. 未实测（不得当成通过）**
- 远端 `strata-poly` 重链与 Wave X1 真机 A/B（二进制仍 `a2af15d8`）。
- `saw4.hip.o` 的 `q4_prep_5in1_window` 新 VGPR/SREG（预期从 `147 VGPR / 177 SREG` 下降）。
- `b2_2200` 的 2.02× 回归是否被 0-Ballot TopK 清除。
- `ov_saw_selected_hot<true,true>` VGPR `107→120` 对稀疏路径的实际影响。
- `wlen=3/4` 下 `prequant_gdn_conv_rN<3,4>` 的真机净收益（静态 ELF 已达标：`v=43/47, sm=2580 B, priv=0, atom=0`）。

---

### 7.13 Wave X2 → X16 全史账本（2026-12-15，git `6a6be9e`..`82d84ef`）

> 由 commit `6a6be9e` / `ccdbea0` / `93e8171` / `82d84ef`、`history://` worker 报告与源码注释回溯整理。

#### 7.13.1 S80 真机吞吐跃迁（有源实测，勿跨 prompt 集混比）

| 版本（MD5/commit） | 口径 | g1 | b2_288 | b2_1280 | b2_2200 | b4_mix | b8_288 |
|---|---|---:|---:|---:|---:|---:|---:|
| X1 `789ffac8` | `--batch-mtp --lookup 0` | 66.76 (`g1_doc288a`) | 126.13 | 112.36 | 93.86 | 171.79 | — |
| X2 `877e59dc` | 同上（0-shfl 首版） | 62.15 | 118.19 | 108.70 | **104.05 (+10.9%)** | 163.65 | — |
| X7 默认（X8 消融基线） | `QSA_FP16_KV=1` | 75.84 | 135.10 | 128.79 | 114.85 | 178.21 | 243.20 |
| X8 `4bffd3be` | s22, `QSA_FP16_KV=1` | 79.99 | 127.32 | 133.83 | 117.93 | **197.72** | **254.95** |
| X9 `33fc8fa9` | s22, `QSA_FP16_KV=1` | 79.07 | 124.91 | 124.53 | 121.82 | 186.08 | 247.05 |
| X14 前后（`ccdbea0`） | X15 侦察读数；prompt 集不同 | 72.7 | 126.19 | — | — | 183.44* | 263.45 |
| X15（`93e8171`） | `GR_FPD=2` 默认改 `b4_288` | — | b2/b8 零回归 | — | — | **182.33→194.22 (+6.5%)** | — |
| X16（`82d84ef`） | FastDflash2 v2（commit） | — | — | — | — | — | count 93.4 tok/s, ctx1024 -20% |

\*口径纠偏：X14 DevOps 的 `b4_mix` 曾用 `[288,288,1280,1280]`（3136 tokens）自定义集；官方 `p4_list` 全 288 prompt，不能直接与 X8 `b4_mix` 对比。X15/X16 的完整 b2/b8/b16 全套 A/B 与二进制 MD5 未在保留的 `history://` 报告中留存，仅列 commit/源码注释单点。

**`split` 平衡（X8 实测）**：`split=22` 是 g1 与 b2 绝对最优（`b2_288 beat 12049` vs s20 12948/s21 12446/s23 12532；两卡 `st0` vs `st1+dr` 差 <242 µs）；`split=23` 对 b4/b8 最优（b4 -131 µs、b8 -668 µs，b8 254.96 tok/s）。X14 另证 `DPARITY_PP=1 vs 0`：`b4_mix 186.61→184.70`、`b8_288 243.18→258.30 (+2.4%, -565 µs)`。

#### 7.13.2 逐 Wave 里程碑与默认开关

- **X2（`877e59dc`）**：6 文件（`saw4`/`attention_overhaul`/`gdn_leap`/`imma_repack`/`imma_u4_experts`/`imma_gr_u4_asym`）0-shfl SMEM 树 + 0-ballot + 原生 SFU（`herd_musa_no_shfl.cuh`、`herd_musa_fast_math.cuh`）。高 CTA 核全胜、低 CTA 0-shfl 反慢（见 §7.13.3）。
- **X3 / X3.5**：`gr_prep` in-place `r_io` 解耦（默认 ON）；`route_top8_batch` 0-shfl 低 barrier 并行 Top-8；GPU1 常驻 draft `tok_embd` + 1-CTA `sym_dev_embed_from_pick_kernel` + 单图 `DRFT2`/`DRW2S2`；U3 LM-head 并行 DP4A/argmax；2-CTA 核（1 CTA/Cluster 零争用）保留 shuffle。
- **X4**：PerHead128 尾融合量化（GDN/QSA→256-CTA U4 `wo`，0 分配）；0-shfl +0B SMEM inline f32→u8；`--vram-reserve-mib` 下限 256 MiB。
- **X5 / X5-B**：GDN `head32_512`/`splitv_scaled` 压 LMEM/VGPR；2-bank GDN/PLE ping-pong；QSA FP16 KV（`HERD_MUSA_QSA_FP16_KV=1` opt-in 默认 OFF，需 `HERD_TQ_KV=saw4k4v`）。
- **X6 / X7**：`route_top8` 256T Rank-Count + 8T SFU Softmax（≤3 barriers）、`router_shgate_fast_rN` 4–5 barrier 1-pass；U3 LM-head VGPR/SMEM 停放与 0-shfl SFU。
- **X8（`4bffd3be`）**：`q4_qsa_topk` 0-atomic SWAR（120.5→94.4/95.5 µs，b2_2200 ~-243 µs/beat）；U3 LM-head R=4 无分支 + `s_ptrs`、`quant_h512` 128T float4、down `tile==1` 复用 `sh`；GDN `seqs4` `WRITE_PH128` + QSA VGPR64/PH128；GR 3-launch single-pass + GDN conv 192-CTA 零尾波 LPT。**默认转正 `WO_PERHEAD128=1`、`MOE_DOWN_PREQUANT=2`**（`DRAFT_BLK40_U4=0` 锁 U8）。
- **X9 / X10 / X11（`33fc8fa9`）**：压 48V 仅 `gu_subr2` 微胜（`down_subr2` 42V 暴退已回退）；单图 `DRW2B` + 8 指针设备表（`DRAFT_ROWS_GRAPH=0` 默认 OFF）；X10 全系当时 S80 全负；X11-A `GDN_DPARITY_PP` 2-bank parity（初版双地址 bug 修复后 X14 默认 ON）；X11-B QSA FP16 Direct1（`DIRECT1_MAX=0` 默认，62V 无净胜）。
- **X12**：`head32_512` 地址空间革命（`leap_snap_of` 改整数偏移，snap 129 BB/16×`ST_B32`→4×`ST_B128`；`INLINE_L2` 限 `tid<256`；`WRITE_PH128` 单 `+R` 栅栏；`h & (k_heads-1)` 消 30 条 64-bit 除法）；X12-B1 `MOE_PER32_DOWN_R64` / X12-B2 `MOE_COMPACT_DEDUP`（均默认 OFF）；多步回滚唯一胜出=全写快照 + K-Bank parity + `ST_B128`（3 快照 ~0.35 ms）。
- **X13-A**：`B=2` 0-VRAM 混合多步投机 `wlen=4..8` + MTP K=1..3（`DRFT3`/`DRW2S3` 单图 24B D2H）+ CPU Suffix；`HERD_MUSA_B2_HYBRID_MAX_WLEN=0`（0/4..8）、`HERD_MUSA_B2_MTP_STEPS=1`（1..3）默认 OFF。
- **X14（`ccdbea0`）**：`GDN_DPARITY_PP` 默认 ON；`perhead128` `R>=4` 去 `asm` 串行化（`R==2` 保留）；双卡 L2 DFlash-2 桥（`HERD_MUSA_DFLASH2_DIR`/`--dflash2`，taps locality guard 要求 `--layer-split<=20`，零拷贝 U3_g256 head，`STRATA_POLY_DF2_GRAPH` 默认 OFF）。
- **X15（`93e8171`）**：自研 `musa_fast_dflash2.{hpp,hip}`（0-spill IMMA U8/0-shfl，2.25× faster，`HERD_MUSA_FAST_DF2` 默认 true）；`GR_FUSE_PREP_DOWN` **默认 2**（`b4_288 182.33→194.22 +6.5%`）；`packed_tiktok` 扩至 **N=4..16 多组**（`n_groups=(N<=8)?2:((N+3)/4)`，`max_g<=4`，`max_rows<=8`，Prime/Steady 环、2-bank `mb_cur/mb_nxt`、dparity rehome）。
- **X16（`82d84ef`）**：X16-A FastDflash2 v2（4-Q-head 共享 KV float4 4-key tile，128T，SMEM 2048 B，≤44 VGPR，3 barriers/4 keys vs v1 36；融合 QKV/KV/GU U8 包；topk16 寄存器标量过滤；仅 tap 层禁 `allow_defer`；commit 记 count 93.4 tok/s、ctx1024 -20%）；X16-B U3_g256 lean 2-row helpers + `s_park`，`U3_SPLIT_SH` 默认 1（后 X37-C 改 0）；X16-C `imma_gr_u4_asym` 无分支 FP16 解码 + `s_park` + R==8 2-pass 2-row（`GR_U4_ASYM` 仍默认 0）。

#### 7.13.3 新增铁律（补充 §7.12.8）

1. **0-shfl 不是无条件更优（Chesterton 边界）**：`mp_21` `__shfl_*` 是 `MUTEX_LOCK_CLUSTER` + 隐式 512 B SMEM，仅高并发（68–272 CTA）争用才慢；≤32 CTA（1 CTA/Cluster 零争用）如 `route_top8`/`router_shgate`/`gr_finish_lo`/`fast_quant`/`head32_512` 换多 `__syncthreads()` SMEM 树反慢 +3..9 µs/call；512T `head32_512` 加 7 个全 block barrier 亏 2.5–4.3 µs/层。
2. **`mcc 4.3.0` 审计**：`llvm-objdump` 对 `EM_MTGPU` 屏蔽；须 `mcc --cuda-device-only -emit-llvm` + `llvm-dis` + `llc -march=mtgpu -mcpu=mp_21` 查 MIR；ELF `.note` 用 `objcopy --dump-section .note=...` + msgpack 解 `mtgpu.kernels`（`.temp_reg_count`/`.shared_memory_size`/`.private_memory_size`/`.global_atomic_count`）。
3. **禁止 `uint64_t→inttoptr` 停放全局指针**：丢 `addrspace(1)` 退化 `addrspace(0)`（4×`ST_B128`→129 BB/16×`ST_B32`）；核参数走 shared regs 不占 VGPR，直接传原生指针。
4. **LLVM 反向优化**：`head32_512` 会提前 `>>16` 解包（+16V）、下沉 `__floats2half2_rn`（+32V）、CSE 保活 32 个 `f`；用单操作数 `asm volatile("" : "+R"(v))` 阻挡（`mcc` 多操作数 `+R` 有风险）；`R>=4` perhead128 去 3 条 memory barrier 才不掉速。
5. **VGPR/SMEM 悬崖与尾波**：256T `≤48V`=4-CTA/MP、`≤64V`=2-CTA/MP、`>64V`=1-CTA/MP；`__shfl*` 隐式 512 B SMEM，3 KiB 悬崖必须按真实 `.note .shared_memory_size` 验；`193 CTA (192+1)` 第 7 波空转，LPT 搭车归 192。
6. **反广播定律（X8/CDM-10A 4/4 证伪）**：`MOE_DEDUP_INLINE_ROUTE` -7.40%、`WO_256CTA_INLINE`/`MULSIG_256CTA_INLINE` -4.91/-4.95%、`GDN_INLINE_R2` -0.18..-0.32%、`QSA_FUSE_MIXED4_PREP` -6.3..-9.3 tok/s；量化/2-CTA 规约留 SLC 热窗。
7. **跨 CTA `__threadfence()+atomicAdd` 是毒瘤**（>100× L2 flush stall，`seams.cpp:3483`）；热核 0 全局原子，route_top8 不融进 router。
8. **Graph 发射墙/多流**：空核 2.15 µs、串行固定税 4.03 µs/核；grid=2 微核 ~7.6 µs（非 prof 45 µs）；同质 Compute∥Compute 1.01×（勿拆），异构 Copy∥Compute 1.23×。
9. **`--layer-split`**：`split=22` 对 g1/b2 最优、`split=23` 对 b4/b8 最优；必须把 GPU1 串行 draft `dr` 计入 `st1+dr`。
10. **SFU / 2 的幂**：`powf/logf/rsqrtf/expf` 走 `herd_musa_fast_math.cuh`（`__MUSA_ARCH__` 判 device）；`h % k_heads`（16）改位掩码。
11. **DFlash-2 约束**：taps locality guard 硬限 `split<=20`（跨卡 tap 收集已由 X17-A 解决）；`MusaFastDflash2` 单上下文槽（双流需双实例/双 KV ring）；`STRATA_POLY_DF2_GRAPH` 默认 OFF；`HERD_MUSA_DFLASH2_SLOTS` 默认 1。
12. **B=2 多步容量**：`wlogits_rows_ >= w+mtp_steps`、`step_snap_` (`--batch+1`)、`snap_places_` (`--window-1`) 自动 clamp；`--batch 2` 下 wlen=8 需 `--batch 8 --window 8`；`DRFT3/DRW2S3` 3-step 单图 24B D2H，`ahead_pos_/ahead_tok_` 只记 Step 0。

#### 7.13.4 已证伪/回归项（X2–X16）

1. **X2 回退**：`q4_prep_5in1_window` V=219+32B LMEM（+408 µs/beat）；低 CTA 0-shfl 改写过慢（`route_top8` +177、`router_shgate` +170、`gr_finish_lo` +136、`fast_quant` +121、`gr_prep` +60、`head32_512<2>` +43 µs）；`lm_head r1_argmax` +90.7 µs、`rN_argmax<2>` +30.9 µs；`ov_saw_skinny_merge` +32 µs、`ov_saw_skinny` +15 µs。
2. **X8 `GR_FUSE_FINISH=1`** +213..+2180 µs/beat；**`MOE_DOWN_PREQUANT=0`** b4 +377/b8 +733 µs；**`GR_FAST_MIN_ROWS=1`** g1 -4.93 tok/s。
3. **X8/X9 `DRAFT_BLK40_U4=1` + `WO_PERHEAD128=1`**：acc -3.3..-18.0pp、wall_tps -0.6..-15.6%；默认 `DRAFT_BLK40_U4=0`（U8 锁）。
4. **X9-A `down_subr2_inline_q512` 49V→42V**：+25.1 µs/层（b4 +478/+395 µs，b8 +673/+604 µs），已回退；X9-B `DRW2B` 门控错配与 capture throw 已修，`DRAFT_ROWS_GRAPH=0` 保持 OFF。
5. **X10 早期全负**：`GR_64CTA_FUSE=1` +851..+3121 µs；`GR_FUSE_PREP_DOWN=2`（叠 GR64）+1102..+3128 µs（X15 单开重测才转正）；`MOE_PER32_H=1` +625..+1362 µs；`GDN_INLINE_0SHFL=2` +106..+266 µs；`MIXED_PREQ_MIN_ROWS=5` +239 µs；`QSA_FP16_DIRECT1_MAX` 62V 无净胜。
6. **X11-A d_parity 初版 bug**：设备双地址不在 `packed_graph_key`，b4/b8 提前分叉；改单固定 4B 设备指针后 X14 默认 ON。
7. **GR_U4_ASYM_FUSED2**（CDM-12B）：rows=2 68 CTA 17× 冗余 `d_exp/r_io`，beat 17.84 vs 15.47 ms；默认 `FUSED2=0`。
8. **其它默认 OFF**：`U3_EXPERTS=0`、`QSA_FP16_KV=0`、`QSA_FP16_DIRECT1_MAX=0`、`GR_U4_ASYM=0`、`MOE_PER32_H/PER32_DOWN_R64/COMPACT_DEDUP=0`、`GR_64CTA_FUSE/GR_FUSE_FINISH=0`、`DRAFT_ROWS_GRAPH=0`、`B2_HYBRID_MAX_WLEN=0`、`B2_MTP_STEPS=1`、`STRATA_POLY_DF2_GRAPH=0`。

---

### 7.14 Wave X17 → X28 全史账本（2026-12-15，未提交工作区）

> HEAD 停在 `82d84ef`（Wave X16），X17–X38 为本地未提交工作。以下默认值均按当前 live 源码核验；全程 `2×MTT S80`（`UD-Q4_K_XL`，`split=22`，`--batch 16 --batch-mtp --lookup 0`，0 VRAM 泄漏）。

#### 7.14.1 B=16 true-R16 与 FastDF2 实机演进（主节点）

| 节点 | `b16_288` tok/s | 关键账本 | 说明 |
|---|---:|---|---|
| X18（`true-R16=1`） | 228.91 | `beat=53.05 ms`；`true-R16=0` 244.11 | X19 汇总基线 |
| **X19**（A1/A2/B/C） | **276.41** | +20.75%；`beat 53.05→43.71 ms`；`st0 47.76→41.87`；`st1 49.55→37.97`；`22×Shared 3.32→0.56 ms` | `B=2/4/8` 默认 `121.91 / 181.30–185.78 / 240.54–245.02` 无退化 |
| **X23-A**（GR R16 2-half 4C） | **316.49**（前 310.68） | `beat 39.25→37.83 ms`；`17×GDN 19.92→18.27`；`5×QSA 6.84→6.32` | up V 64–75→30–35（4C）；down 86→50/53（2C） |
| **X23-B**（FastDF2 part256） | — | `part 2.187→0.647 ms`（3.38×）；`topk_sel 2.542→1.003 ms`；`draft 10.289→8.793 ms` | V=38、SMEM 2464 B 4C |
| **X24-A**（eager draft `whole_rec_`） | — | `dr 3.724→3.633 ms`（−91 µs/call） | 恢复 SharedAppend/moe_sum_later/deferred combine |
| **X26 + X28（开箱零-env）** | **322.65（裸跑 324.81）** | `beat 37.693→37.147 ms`；`st0 37.204→36.739`；`st1 34.145→33.689`；`acc=69.11%` | FastDF2 `head 2.484→1.344 ms`、`topk_sel 1.002→0.488 ms`、`draft 8.603→7.081 ms`；`g1_doc288a 50.03`（`STRATA_DCUT=0`） |

零代码探针（X26–X30 期双卡实测）：`HERD_MUSA_ROUTER_FAST=0`（2676 B inline vs `fast_rN` 8,820 B SMEM 悬崖）→ `st0 −0.193 ms`、`wall_tps 325.55`；`U4_DENSE_R16_M1=1` 关闭后 `17×GDN +0.84 / 5×QSA +0.37 ms`（净赢）；`GR_R16_SPLIT_INJ4=1` +1.10 ms（负）；`split=22` 为 B=16 最优（`st0 42.90` vs `st1 39.48 + dr 3.84 = 43.32`，差 <0.5 ms；21/20/23 单侧加重 1.5–4 ms/beat）。

#### 7.14.2 逐波机制与代码落点

- **X17-A** 跨卡 DFlash-2 taps + Split-K Attention（`kFastDf2AttnSplitK=4`、`use_splitk=eff_ctx>=128`、`sym_pp_scatter_g0_taps_async`）。
- **X17-B** `GDN_SLC_DIRECT` / `WO_SLC_DIRECT`（默认 **OFF**；S80 ELF `slc<4> V=92 / slc<8> V=124 PRIV=136` vs orig `V=50/58 PRIV=0`）。
- **X18-A/B** R16 MoE dedup GU/DOWN + U3 lmhead `r8_argmax grid.y=2` + `imma_moe_h_preq_scratch` 128 KiB；`B=16 true-R16` 分组（`PackedStageRows(8,16)`、`HERD_MUSA_B16_TRUE_R16` 默认 ON、8 B parity buffer、8 槽 DRWB/DRBT 乒乓）。
- **X19-A1/A2/B/C/D/E** `q4_moe_sum_later` n∈[1..16] + router n<=16 + PH128 ABI rows<=16；GDN seqs8 `WRITE_PH128`；GR R16 2-chunk；U3 lmhead split4 2C；FastDF2 U4（默认 OFF）；`GR_U4_ASYM_INPLACE_R`（默认 ON）+ down 2-deep `wv_nxt`。
- **X20-A/B/C/D/E** `defer_drwb` m<=8/hit_n<=8 + 2-bank DRW2B；`use_dparity_pp max_g<=8` + GDN/PLE `seqs8_dparity`；`gdn_conv_seqs4_rN<4/8>` `do_ba` 前移；PerHead128 256cta 拆 `load_chunk`+`volatile s_ep`、`prequant_256cta_rN<16>` opt-in；FastDF2 topk16 129→1 barrier。
- **X21-A/B/C** `GDN_SEQS8_INLINE_L2`（实测变慢→默认 OFF）；U3 dedup 加 mid-block `asm` fence + R=16 支持；`DRW2B_SINGLEPASS_R16`（默认 ON，单遍消 2× 198.7 MB lm_head + ~220 MB MoE）。
- **X22-B/C** FastDF2 topk16 bank-free；GR R16 single-launch 2-half（默认 ON）。
- **X23-A/B** `GR_R16_2HALF_GRID`（默认 ON，up 30–35 4C / down 50/53 2C）；`FAST_DF2_PART256`（默认 ON）。
- **X24-A** `DRW2B_EAGER_WHOLE_REC`（默认 ON）：`whole_rec_=true`（原 `=recording_` 笔误）。
- **X25-A/B** `GR_R16_SPLIT_INJ4`（默认 OFF，+1.10 ms）；`U4_DENSE_R16_M1`（默认 ON，`<1,false,2>` V=63 2C）；`U3_LMHEAD_SLC_SWIZZLE`（默认 ON）。
- **X26-A1/A2/B** `U3_R4_2C_PREQUANT`（默认 ON，V=62 2C，FastDF2 head 1.85×）；`MOE_GU_R16_PREFETCH`（默认 ON）；`FAST_DF2_TOPK_B16`（默认 ON）。
- **X27** 纯只读侦察（GDN B=16、QSA 15-launch、FastDF2 layers/ingest、MoE R16 剩余空间）。
- **X28-A/B** `fast_quant_compact_u8_kernel` 增 `n_in==6144` 1-pass；`GDN_SEQS8_ZERO_SHFL`（默认 OFF，512T 多 barrier 挂死）；保留 conv `float4 w4`+`rsqrtf_fast`（`17×GDN 18.16→18.01 ms`）。

#### 7.14.3 环境变量默认总表（当前 live）

`HERD_MUSA_B16_TRUE_R16=ON`、`GDN_DPARITY_PP=ON`、`GR_R16_SINGLE_LAUNCH=ON`、`GR_R16_2HALF_GRID=ON`、`GR_R16_SPLIT_INJ4=OFF`、`GR_SINGLEPASS_DOWN=OFF`、`GR_INPLACE_R=ON`、`GR_FUSE_PREP_DOWN=2`、`GR_U4_ASYM=0`、`GR_U4_ASYM_INPLACE_R=ON`、`GR_U4_ASYM_FUSED2=OFF`、`U4_DENSE_R16_M1=ON`、`U3_LMHEAD_SLC_SWIZZLE=ON`、`U3_LMHEAD_R8_SPLIT4=ON`、`U3_R4_2C_PREQUANT=ON`、`DENSE_256CTA_R16=OFF`、`U3_DENSE_R8_LOGITS=OFF`、`MOE_GU_R16_PREFETCH=ON`、`U3_DOWN_PREQUANT=ON`（X30-A起）、`U3_SPLIT_SH=0`（X37-C后；X17–X28 时为 1）、`WO_PERHEAD128=ON`、`WO_PERHEAD128_R16=OFF`、`GDN_SEQS8_INLINE_L2=OFF`、`GDN_SEQS8_ZERO_SHFL=OFF`、`GDN_SLC_DIRECT=OFF`、`WO_SLC_DIRECT=OFF`、`DRW2B_SINGLEPASS_R16=ON`、`DRW2B_EAGER_WHOLE_REC=ON`、`DRW2B_R16_GRAPH=OFF`、`QSA_FP16_KV=OFF`、`FAST_DF2_U4=OFF`、`FAST_DF2_PART256=ON`、`FAST_DF2_TOPK_B16=ON`、`FAST_DF2_PROF=OFF`。

#### 7.14.4 已证伪 / 雷区（X17–X28）

1. `DENSE_256CTA_R16=1`：+5.48 ms/beat（268.93 tok/s），保持 OFF。
2. `U3_EXPERTS=main`（X19–X24 期）：U3 dedup `V=76–79/68–71` 1C + DOWN 无 `PREQUANT_H` → `22×Routed 13.34→21.22 ms`，须先压 V≤64 与预量化。
3. `GDN_SEQS8_INLINE_L2=1`：`17×GDN 23.13 vs 22.64 ms`、`wall 266.40 vs 279.17`，默认 OFF。
4. `GDN_SEQS8_ZERO_SHFL=1`：512T barriers 3→8 触发 MTGPU `StructurizeCFG+CONDEND_ALWAYS+BARRIER_LM` 挂死，默认 OFF。
5. `FAST_DF2_U4=1`：layers 3.723→3.899 ms 且 doc288b acc 25.8→18.0%；`U3_DENSE_R8_LOGITS=1`：head 2.662→4.515 ms（+1.88 ms）；均保持 OFF。
6. `GR_R16_SPLIT_INJ4=1`：+1.10 ms/beat；`WO_PERHEAD128_R16=1`：GDN n=16 64-barrier +3.01–3.51 ms；保持 OFF。
7. `DRW2B_R16_GRAPH=1`：`wkey` 含每行随机 `all_seq`/`seq_room_key_for(pos,1)` 致 ~128+ 冷录（~3.64 ms/beat）并挤占主图 LRU；保持 OFF。
8. **`dr` 比较必须按 calls/beat 归一化**：`QSA_FP16_KV=0` 单次 `dr=1.717 ms`（3.65 calls/beat=6.26 ms/beat）反比默认 1.06×3.69=3.90 ms/beat 慢 +2.36 ms/beat（X30 纠正）。
9. `ROUTER_FAST` 8.8 KiB SMEM 悬崖：`fast_rN` `SMEM=8,820 B`；`=0` 切 2,676 B inline 核 → `st0 −0.193 ms`、`wall_tps 325.55`。
10. `B=16` 差距定位：GPU0 22L 字节下限 11.33 ms（~1,170 tok/s）vs 实测 37.28 ms（~350 tok/s），3.3× 主要在非 MoE（GDN/QSA 15 launch/L、GR 44/beat、微核占用率悬崖）；Routed MoE 已达 ~70% 持续带宽。
11. FastDF2 `--dflash2` 当前仅 B=1 接通（`q4_1->draft_=false, block_guess_=true`），B=2 Tik-Tok 接入需新 `musa_sym_pp_bgen_df2_tiktok`、2 槽 `tap_slots[2]`、清零 `df2_pending_n_` 防 `flush_df2_pending()`；`x15a` 全文件禁止 `__shfl*`。

---

### 7.15 Wave X29 → X38 全史账本与最新实锤（2026-12-16）

> Wave X17–X38 为本地未提交工作区。本章已按本轮主 session 真机裸核微基准与 `decode.cu.o` ELF 审计纠正早期报告中的过时判断。

#### 7.15.1 逐 Wave 核心落点（X29–X38）

- **X29–X31**：QSA 15-launch（FP16）/17-launch（SAW4）账本；GR R16 4-launch/GR；U3 DOWN 预量化 `imma_u3_quant_h512_batch_kernel` + `PREQUANT_H`；GR `prep_r16` 0-shfl（默认 ON）；GDN `conv seqs8` `__launch_bounds__(128,8)` + `PROFILE_GDN_STEP`；Router `imma_u8_router_shgate_preq_r4_kernel` 4C 0-shfl 默认 ON；GDN `block_sum_128` 0-shfl 树序。
- **X32-A/E（重大）**：给 `tid`/`b32` 加 `#if defined(__MUSA_ARCH__) asm volatile("" : "+R"(tid))`（空 asm、0-ULP）阻断 mcc LICM 把循环不变量提出循环造成的 ~15–20 VGPR 虚占；U3 GU `<16,false>` 58→**41**、`<16,true>` 61→**45**、DOWN `<16,false,true>` 48→**40**、`<16,true,true>` 52→**44**（全 R 4C/PRIV=0/ATOM=0）；U3 `22xRouted` 19.5–20.1→**12.74 ms**，端到端 324.19 tok/s（acc 60.17% vs U4 67.44%，未默认）。`HERD_MUSA_ROUTER_PREQ_4C` 默认 ON。
- **X32-C / X33-A/C/D/E / X34-A/A2**：QSA step-64 `HERD_MUSA_QSA_SEQS_STEP64` 默认 OFF；DRW2B 12-stage profiler；GDN state Variant D（删多余 WAR barrier + pin/asm 前移）落盘但 `SEQS8_ZERO_SHFL` 默认仍 OFF；U3 `lmhead_r8_64col` 默认 ON；U4/U8 `souter_decode_n8` 4C（U4 `<2,true>` V=46 SM=20）；`GR_R16_PIGGYBACK_INJ` 真机 +0.53 ms 后默认 OFF；`GR_R16_SPLIT_INJ4` 默认 OFF。
- **X35-A/B/C/D**：`ov_fp16_seqs8_scan/merge` 真机 SH=258/280 反慢 +0.09 ms → opt-in OFF；`DRW2B_COMBO_H2D`/`DRW2B_D2H_STREAM` live 默认 OFF；`U3_SPLIT_SH=0` 无 bug 已翻案；`noApin`（删 `u3_dp12_u4_r2` 的 a0/a1 `+R` pin、保 w0/w1/w2 pin+fence）NOP −9..−11 / INLINEASM −48 / ops −57..−59，V 不变。
- **X36-A/B/C**：`fast_quant_compact_u8_0shfl_kernel`（rows≥8 默认 ON，SMEM 1088 B，0 shfl）；`HERD_MUSA_MOE_R16_COMPACT_PLAN` live 默认仅 `=1` 开；X36-C 落盘 `noApin`。
- **X37-A/B/C**：GR R16 `UP_16ROW`/`DOWN_16ROW` ELF V≤48 但真机回归 +0.46..0.97 / +0.52..0.58 ms/beat → 默认 OFF；MoE R16 `subr4` 默认 ON；`HERD_MUSA_U3_SPLIT_SH` 默认 0。X36A+X37B：`b16_288 310.32→321.69`、`b16_16uniq 287.64→300.46`（1280/1280 token 0-ULP）。
- **X38-1**：`subr4` GU R16 按 `m_sub<=2`/`else` 分支局部化 `ag0..3`、`wg_it` 并守卫 `sm.sp` 写回；真机 `x38v2_base`（仅开 X38-1）**`b16_288=331.73 tok/s`（+10.04 vs X37B）、`b16_16uniq=302.81`**；ELF 实测 `V=52, SMEM=2200, PRIV=0, ATOM=0`（仍超 48-VGPR 4C 悬崖 4 个寄存器，尚有 4C 余地）；独立 QA 3/3 PASS（19/19 变异体、毒化 SMEM 256-fiber 0-ULP）。
- **X38-2**：U4/U8 `souter_smemb`（128-lane 合并 LDG.128→XOR-swizzle SMEM-B）。
  - **U8**：0-ULP；`4096×2048 r16` 裸核 **13.94→11.39 µs（−18.3%）**、`2048×2048 r16` 13.22→13.76 µs；端到端 `x38v2_u8` **`b16_288=337.08 tok/s`（+5.35 vs base）**；ELF `V=38/39, SMEM=2080, PRIV=0`。
  - **U4**：真机双证伪——`12288×2048 r16/r15/r9` 全部 `bad_r0_7=73728, bad_r8_15=0`，且裸核 **93.84 → 131.33 µs（慢 +37.5%）**；ELF `V=36/37, SMEM=2080`；已改回默认 OFF（`imma_u4_experts.hip:19714`）。
- **X38-3**：GR R16 Native IMMA `imma_gr_down_imma_r16_kernel` / `imma_gr_up_gate_mean_imma_r16_kernel`。
  - 非饱和 `gate` + `UPDATE_R=false/true` 真机裸核均 **严格 0-ULP（`bad_r0_7=0, bad_r8_15=0, bad_rio=0, maxd=0`）**：`GR_DOWN` `V=45, SMEM=2080, PRIV=0`（裸核 61.31 vs 2half 55.07 µs；端到端 `x38v2_gr_dn` **`b16_288=334.53 tok/s`（+2.80），beat 36.206→35.942 ms**）；`GR_UP` `V=40, SMEM=2208, PRIV=0`（裸核 **56.84→51.90 µs, -8.7%**；端到端单开 `x38v2_gr_up` 的 `beat` 实际也缩短 **36.206→35.978 ms**，此前表面 `324.57 tok/s` 是被同轮 `QSA_FP16_KV=1` 非确定性拖低 `acc_pct` 62.3%→59.87% 冤枉，**代码本身 0-ULP 有效**，待 `QSA_FP16_KV=0` 严格终验后定默认）。独立 QA `musa_wave_x38_gr_r16_imma_test.py` 6/6 PASS（32/32 变异体、`mprotect` OOB、WAR 见证）。

#### 7.15.2 B=16 实测演进与当前关键路径

| 臂（`split=22, --batch 16 --batch-mtp --lookup 0`） | `b16_288` tok/s | `b16_16uniq` tok/s | 备注 |
|---|---:|---:|---|
| X32/X34 OOTB U4 | 317.61（clean 317.58） | — | U3 4C 324.19（acc 60.17% vs 67.44%） |
| X36A+X37B | 321.69 | 300.46 | 1280/1280 0-ULP（无 `QSA_FP16_KV`） |
| X38-1（`x38v2_base`） | **331.73** | **302.81** | +10.04 vs X37B |
| X38-2 U8 smemb | **337.08** | — | +5.35 vs base；`beat 36.21→35.67 ms`，`st0 35.37→34.99`，`st1 32.65→32.23`，`dr 3.67→3.56` |
| X38-3 GR IMMA DOWN | **334.53** | — | +2.80 vs base；`beat 35.94 ms` |
| X38-3 GR IMMA UP | *(324.57 系 QSA_FP16 漂移)* | — | `beat 35.98 ms`（−0.228 vs base），0-ULP，待确定性定默认 |
| `--draft-vocab 32768` | — | — | GPU1 `dr 3620→2909 µs/call`（−711 µs），`wait_dr 3005→2250 µs` |

- 关键路径：GPU0 `st0=34.24 ms` vs GPU1 `st1=31.73 + dr=3.58~3.88 = 35.31–35.61 ms` → **GPU1 是关键路径**；`17×GDN=17.55 ms (1.03/L)` 含 2×GR+gdn+router；`5×QSA=6.04 ms (1.21/L)`；`22×Routed=11.83/15.34 ms`。GPU0 理论下限 11.27 ms，当前仅达 ~31%。
- **X38 全部 6 个臂当时带 `HERD_MUSA_QSA_FP16_KV=1`**（默认 OFF 且已实锤非确定性），所有转默认项必须在 `QSA_FP16_KV=0` 下做严格 0-ULP 终验。

#### 7.15.3 专项侦察定论（X38-A/H/C/E 等）

1. **`QSA_FP16_KV=1` 非确定性根因锁定（X38-H 完整审计）**：
   - 现象：仅开 `QSA_FP16_KV=1` 跑 `NM16 b16_288`（无 `--batch-mtp`），16 槽（p4×4 同 prompt 副本）同次运行内 slot 3/7/11/15 在 token 8 分叉，跨运行在 slot 5/7/15 复发；异常槽恰为每 4-row chunk 的第 4 槽（`slot==3`）；关 `QSA_FP16_KV=0` 全确定。
   - 静态逐行审计 `qsa_fp16_musa.hip` 与 `imma_u4_c64_perhead128_256cta_rN_kernel<8>` 无竞争/越界/未初始化读（score_/q8_/awork_/idx 均足量，ELF ≤64 VPR）。
   - 最高嫌疑：**prefill `attend_batch`（`seams_cuda.cpp:1633-1637`，仅 `n>=32` 且 `!at` 触发）** → `cublasGemmStridedBatchedEx` → `mublasGemmStridedBatchedEx` 或回退 `herd_musa_gemm_strided_f16_fallback`（其 `ScratchPool` 在 capture/多流下有真实缺口，且输入是 `strideA<lda` 交错批布局）；SAW4（`QSA_FP16_KV=0`）同位置走自研确定性 `attend_prefill_turbo3`，完全不经 `attend_batch`。次高嫌疑：NM16 独有的 `n<=8` PerHead128 `wo` + `g_pending_ph128` 脆弱契约（`ov_fp16_merge_core` 在 ph128 分支不写 `att_`，若消费失败会静默读脏 `att_`）。
   - **最小零代码证伪实验（下一波立测）**：① `--prompt-batch 16`（使 prompt read 分块 `n=16<32` 跳过 `attend_batch`）看是否变确定；② `HERD_MUSA_WO_PERHEAD128=0` 关 perhead128 看是否变确定。
   - **收益**：修复后 2 流立即回收 `-3.2~+12–19 tok/s` 且 16 流回收 `QSA_FP16` 的 `+1.2–1.45 ms/beat`；同步加固 `merge` 永远写 `att_`、`lin_raw` 仅在成功消费后清 pending。
2. **`5xQSA` 提速账本**：`q4_can_perhead128_wo` `n<=8 → n<=16`（下游均已支持 rows≤16，省 0.2–0.4 ms/beat）；`q4_prep_fp16_rows_host_musa` 8 行 1 发射（省 10 launch/beat）；`wk/wv/idx_k` 4 路融合（32/8 CTA 欠饱和，省 0.1–0.2 ms/L）；`splits` 按 `room=1024` 强拆 32 splits 致 `n≈300` 仅 10 keys/split 且 84–169 MB/beat partial 读写（`splits` 按波几何封顶或按真实 `n_keys` 桶选）。
3. **`U3_SPLIT_SH=0` 翻案 + `noApin`**：`SPLIT_SH=0` 与 `=1` IR/ELF 同构，X35 单次分叉系基线自身随机污染；`noApin` 删 `a0/a1` 的 `+R` pin、保 `w0/w1/w2` pin+fence，V 不变、ops −57..−59；不动 `DEFER_LOAD`（解耦 +4V 顶 48 悬崖）。
4. **`mp_21` 硬件能力定论（X38-E）**：`__MUSA_ARCH__=210`；`__MUSA_QY2_MMA__`/`__MUSA_SUBBYTE_IMMA__`/`__MUSA_AMPERE_MMA__`/`__MUSA_PH1_TCE__` 全部未定义 ⇒ **无隐藏 FP16/BF16/INT4 Tensor Core**；可用最高矩阵原语仅 unsigned `__dp4a` 与 `__musa_imma_m16n8k16_mma`（已在用）。mublas 无原生 U4/U3 反量化 GEMM，decode 不值得。**继续挖指令级新原语预期≈0**。
5. **B=16 `wlen<=2`/`max_rows=16` 硬墙**：`sym_pp_packed_mtp_stage0/1`（`seams.cpp:12359,12648`）、`PackedSlot.toks[2]`、`max_rows=16`、`static_assert(gm::max_rows==16)`；wlen=3 需 24 行/3-bank/全 R24 核；改 5 slot×3 行→4 组会使权重读×2；保持 B=16 单步 MTP，多步投机主攻 B=2。
6. **GPU1 `dr=3.58 ms` 拆账（X38-G）**：`lm`（131k）1.04 ms (25.6%)、`moe` 0.54 (13.3%)、`h2d` 0.46、`prepAll` 0.43、`dproj` 0.26–0.38、`attend` 0.33、`3×GR` 0.53、`eh` 0.09、`router` 0.07、`d2h` 0.15–0.24。`DRW2B_R16_GRAPH` 默认 OFF（key 爆炸来自 `all_rows[i].seq` 的 2^8 子集 + `d_dst/h_dst`；改设备端 16 指针表 + `any_sparse=false` 固定形状图可将 key 压到 8–16 个）。`--draft-vocab 32768` 已实测 `dr 3620→2909 µs`。
7. **16 流 GR `prep` 4× combine 冗余与 `GR_U4_ASYM`**：`do_moe=true` 时 `prep_r16` 4 个 `ks` CTA 每行重复读 `fo+Σw_k d_exp`（4.5 MiB vs 1.125 MiB），但工作集 <2 MiB SLC 吸收大半且拆核有 launch/CsFence 负证据（M10-S1 -0.82..-1.47%；`GR_FAST_MIN_ROWS=1` b2 略降），上限仅 ~0.2–0.5 ms/beat；`GR_U4_ASYM`（−44~−47% GR 字节）R==8 自身 2-pass 重读权重 + 16 流 2×8 chunk 放大成 4×，16 流不可直接用；2 流需先压 ≤48V 去尾波。

#### 7.15.4 当前证伪/默认 OFF/雷区清单（勿再踩）

- `HERD_MUSA_U4_DENSE_SOUTER_SMEMB`：**已改回默认 OFF**（真机 rows 0..7 错数 + 裸核慢 +37.5%）；`U8_DENSE_SOUTER_SMEMB` 默认 ON 且 0-ULP + 4096×2048 快 -18.3%。
- `HERD_MUSA_DENSE_256CTA_R16=1`：+5.35 ms/beat 回归（272.04 tok/s），OFF。
- `HERD_MUSA_GR_R16_UP_16ROW` / `DOWN_16ROW`：真机 +0.46..0.97 / +0.52..0.58 ms/beat 回归，OFF。
- `HERD_MUSA_GR_R16_PIGGYBACK_INJ`：+0.53 ms/beat 回归，OFF；`GR_FUSE_FINISH` −1.3%~−6.1%，OFF；`GR_R16_SPLIT_INJ4` 无实测正收益，OFF。
- `HERD_MUSA_GDN_SEQS8_INLINE_L2` OFF；`GDN_SEQS8_ZERO_SHFL` 512T 挂死 OFF。
- `HERD_MUSA_QSA_FP16_SEQS8` +0.09 ms 回归 OFF；`QSA_SEQS_STEP64`/`QSA_SPLIT_STEP` 破 0-ULP 且更慢保持 step-32；`QSA_FP16_DIRECT1_MAX` 默认 0；`QSA_FP16_KV` 默认 OFF（存在非确定性，未修复前禁开）。
- `HERD_MUSA_WO_PERHEAD128_R16` +3.01 ms 回归 OFF；`MOE_R16_COMPACT_PLAN` 仅 `=1` 开；`ATTN_XN_CACHE` OFF；`U3_EXPERTS` OFF（2 流实测 beat 反而慢 +520..590 µs，见 §7.16）；`DRW2B_R16_GRAPH` OFF；`DRW2B_COMBO_H2D`/`D2H_STREAM` OFF；`U3_LMHEAD_R8_16ROW=1` b8 -7.71% OFF；`DRAFT_BLK40_U4=1` g1 -3.6% OFF；`U3_SPLIT_SH` 默认 0。
- `HERD_MUSA_GDN_VSPLIT_WO=2|4`：**`=1` 静默 OFF（合法值仅 `2`/`4`！）**；2 流实测 `=4` `beat +52..87 µs` 零净胜（非 0-ULP），见 §7.16。

---

### 7.16 DFlash-2「2 流转伪多流」全史考古裁决与 2 流现状（2026-12-16）

> 回应历史被多次 session 压缩淹没的既定方针：「**DFlash-2 把 2 流转化成伪多流**」以及当下 **2 流（`B=2` Tik-Tok）** 与 **16 流（`B=16`）** 的真机基线与主攻清单。

#### 7.16.1 总裁决：DFlash-2「2 流转伪多流」路线成没成？

- **没有成。准确事实**：
  1. **已做成的是 `B=1` 单流链路 `MusaFastDflash2`**：X14-B → X15-A → X16-A → X17-A → X19-D → X20-E → X22-B → X23-B → X25 → X26 → X28，把单次 `draft()` 从上游 `dflash2_poly` 的 **24.2 ms** 降到 **6.4–7.1 ms**（`ingest 0.72 / layers 4.0–4.4 / head 1.34 / topk_sel 0.49`）。但 `g1_doc288a` 仅 `45–50 tok/s`（`STRATA_DCUT=0` 最高 50.03），仍低于同机原生 `--batch-mtp` 的 `68–79 tok/s`（仅 `count` 语域 X16-A 曾达 `93.43 tok/s`）。
  2. **`B=2` 双槽伪多流（每槽 8 行、合计 16 行）从未接线、从未实测**：X17/X19/X20 给出了蓝图，但没有任何后续 devops 落盘；`B=2` Tik-Tok 主循环 `musa_sym_pp_bgen_mtp_tiktok`（`seams.cpp:14455+`）硬门要求 `e1->draft_`，而 `musa_dflash2_split_init` 写死 `q4_1->draft_=false; block_guess_=true`（`seams.cpp:11518-11521`），`musa_dual_batch_mtp_enabled` 显式拒绝 `block_guess_`（`batch-copy-draft/src/seams.cpp:519`）⇒ `steps_guesses()==false`，跑 `--batch 2 --dflash2` 直接退回无草稿 Plan A/B 慢路径。
  3. **最新真机实锤（本 session，`split=22`, `QSA_FP16_KV=0`）**：`df2_g1_b2_live`（`HERD_MUSA_DFLASH2_DIR=/home/kunweiz/models/Qwen4-35B-A3B-DFlash2-gguf2st`）日志打印 `[herd-df2] loaded 1-slot DFlash-2 on GPU1 (layers=5, block=8, taps=5, g0_taps=1, max_drafts=7, window=8, head=U3_g256, fast_imma=1, fast_vram_mb=532.8)`；`g1_doc288a = 48.05 tok/s (acc=28.3%, 54/191)`；`b2_288 = 97.26 tok/s` 且相对 `b2_det_base` **`0/2 diff`**（白占 GPU1 532.8 MiB 且退化）。
- **为什么曾被淹没**：2026-11-28 RX6800 旧 `features/dflash2/` 已被彻底删除且 `AGENTS.md §4` 只保留旧结论；X15–X38 全在未提交工作区，`history://` 完整保存了全部 260+ 历史作用域（`steward-recon-x17-b2-tiktok-dual-df2-and-shared`、`steward-recon-x20b-b2-df2-and-gdn-4c`、`steward-recon-x29d-b1-dflash2-verify-and-offer`、`steward-recon-x31d-fastdf2-layers-45ms` 等）才有完整真相。
- **X38 新底座下重启可行性**：X38-3 已把 16 行 verify 从旧 X17 估算的 53 ms 降到 `st0 34.24 / st1 31.73 + dr 3.88`（8 行 ~18–20 ms）；若按 X31-D 蓝图把 FastDF2 `layers` 从 4.5 ms 压到 ≤2.0 ms、`draft` 降到 ~4 ms，并做双槽异步 `draft_launch/finish` + 自适应 `k`（低接受退 k=1..2、高接受开 k=4..7）：平均接受 ≥3.0 tok/轮即破 150 tok/s，高接受域（重复/代码）可达 200+ tok/s。**需要补的三步**：① `MusaFastDflash2` 双槽共享权重 + 异步接口 + 独立 `tap_slots[2]`；② 新 `musa_sym_pp_bgen_df2_tiktok`（先 ndraft=1 `wlen=2` 最小闭环）；③ 修 `df2_pending_n_` 误触发并压 `layers` 到 ≤2.0 ms。

#### 7.16.2 2 流（`B=2` Tik-Tok）理论 Roofline 与最新确定性实测基线

- **理论物理下界（`--lookup 0`, `wlen=2`, `rows=2`, ctx=288, `split=22`, 407.75 GB/s/卡）**：GPU0 `st0` 1,234.81 MB → 3.03 ms；GPU1 `st1` 1,192.32 MB + `dr` 172.24 MB = 1,364.56 MB → **3.35 ms（瓶颈）**；`acc=0.70`（1.70 tok/beat）→ **理论极限 ≈ 508–522 tok/s**。每拍总流量 ~2,599 MB（`30×GDN 60.29 MB/L + 10×QSA 41.98 MB/L + lm_head 198.66 + dr 172.24`），实测 `13.4 ms` 仅跑 `~194 GB/s`（双卡持续带宽 23.8%，4.0× 鸿沟）。
- **双卡已 97% 满载平衡**（`st0 ≈ st1+dr` 差 <0.2–0.4 ms）：单边优化收益被另一卡钳住，必须成对降或重扫 `--layer-split`。

**2 流确定性基线 + 4 个被压缩埋没的开关真机实锤（`split=22`, `QSA_FP16_KV=0`, `--batch-mtp --lookup 0`，远端 `md5=22232eeded6b300f246e1d9042889e34`，0 VRAM 泄漏）**：

| 臂 | `b2_288` tok/s | `b2_1280` tok/s | `beat (ms)` | `st0 / st1 / dr (ms)` | `acc_pct` | 0-diff vs base | 裁决 |
|---|---:|---:|---:|---|---:|---|---|
| `b2_det_base` | **115.63** | **121.57** | 13.34 / 13.43 | 13.22 / 11.54 / 1.60 | 64.8 / 72.7 | REF | 当前确定性基线 |
| `GDN_VSPLIT_WO=4` | 121.63* | 121.37 | 13.39 / 13.51 | 13.20 / 11.60 / 1.57 | 68.8 / 68.0 | `0/2, 0/2` | **beat 反慢 +52..87 µs**（`b2_288` 虚高系 acc 漂移），非 0-ULP，零净胜 |
| `GR_U4_ASYM=g128` | 109.71 | 120.10 | 13.66 / 13.62 | 13.50 / 11.84 / 1.59 | 59.4 / 70.3 | `0/2, 0/2` | **双败**（beat +190..328 µs 且 acc 降） |
| `B2_WLEN3=2 + MTP_STEPS=2 + HYBRID=4 + --draft-vocab 32768` | 110.84 | 98.14 | 17.18 / 17.48 | 16.15 / 14.10 / 2.45 | 47.2 / 56.7（产出 **1.94 / 2.13 tok/beat**） | `0/2, 0/2` | **有效产出 +18~23%，但 beat 暴涨 +28.8%**（`rows=3` 掉慢核且 `fb_dr=126` 回退） |
| `U3_EXPERTS=main` | 117.70 | 114.55 | 13.86 / 14.02 | 13.78 / 12.12 / 1.59 | 67.2 / 80.5 | `0/2, 0/2` | **beat 慢 +520..590 µs**（3-bit 解包在 rows=2 抵消 −23% 字节；加载快 11s、省 3.6 GiB） |

（*此前 `GDN_VSPLIT_WO=1` 实测 116.65/122.11 系 `=1` 静默 OFF 的假阴性；合法值为 `2` 或 `4`。）
另：`--draft-vocab 32768` 单次 `dr 1668→1405 µs`（`acc=73.59%` 不变，历史 §7.12.7）。

#### 7.16.3 2 流与 16 流下一步主攻路子

**2 流（破 130 → 200+ tok/s，核心矛盾：单拍 `wlen=2` + 4.0× 带宽鸿沟）**：
1. **DFlash-2 2 流伪多流 + 修复 `rows=3/4` 掉档**：① `B2_WLEN3=2 + MTP_STEPS=2` 已证明有效产出可到 **1.94–2.13 tok/beat（+23%）**，只要修掉 `rows=3` 慢核掉档（`wqkv_gate` 12288 走 `direct<4,false,1>` 无 fw_rN 特化、MoE `r2→r4`、GR `<2>→<4>`、QSA rows=3 无特化）与 `fb_dr=126` 回退到单图 `DRFT2/DRW2S2`，即可把 beat 压回 ~14 ms 并破 145–155 tok/s；② 完整 `MusaFastDflash2` 双槽异步 `wlen≤8` + `layers 4.5→≤2.0 ms`（见 §7.16.1）。
2. **根治 `QSA_FP16_KV=1` 非确定性**：零代码先测 `--prompt-batch 16` 与 `WO_PERHEAD128=0` 二分定位 `attend_batch` vs `perhead128`；修后 2 流可安全吃到 `QSA_FP16` 的 `−3.2~+12–19 tok/s` 与 `q4_can_perhead128_wo n<=16`（省 `wo` 前量化）。
3. **双卡成对降 GR/GDN/QSA + 清 `__shfl_*`**：`2×GR` 占 ~34%（`imma_gr_u4_asym` 在 2 流反而慢，需先重做 R=2 4C 压 ≤48V 去 68 CTA 尾波）；GDN state 压缩（per-row INT8/FP8 将 90 MiB/beat 砍半，需 KL/top-1 门禁）；QSA `splits` 按真实 `n_keys` 桶选（消 84 MB/beat scratch）+ `prep_fp16_rows` 8 行单发 + `wk/wv/idx_k` 融合；全仓清剿剩余 `__shfl_*` 与 5 处 `__ballot_sync`。

**16 流（339–345 → 400+ tok/s 当前收口后方向）**：
1. 立即严格 0-ULP 终验 `X38-1 (331.73) + U8 smemb (337.08) + GR IMMA DOWN (+2.80) + GR IMMA UP (beat -0.228)` + `--draft-vocab 32768`（`dr -711 µs`，目标 **345–355+ tok/s**）。
2. GPU1 关键路径 `dr` 固定图化：设备端 16 指针表 + `any_sparse=false` 固定形状图（压 key 8–16 个，省 0.3–0.5 ms/beat）+ `blk.40` 瘦身。
3. `subr4` GU `V=52 → ≤48` 恢复 4C（当前仍差 4 个 VGPR）；GR `prep` 4× combine 冗余（同二进制 A/B 上限 ~0.2–0.5 ms/beat）；QSA `5xQSA 6.0 ms` 治本。

---

### 7.17 Wave X39 → X42 交付快照与真机定音（2026-12-16 晚）

> 本节记录 Wave X39 → X42 在生产 `strata-poly` 源码中落盘的能力、真机定音实测与前代证伪项。全部代码零修改 `third_party/upstream/`（`git -C third_party/upstream status --porcelain` 空）。

#### 7.17.1 已落盘新能力（Wave X39 → X42）

| Wave | 模块与文件 | 实质能力与默认值 | 本地 QA 状态 |
|---|---|---|---|
| **X39-1a** | `features/grouped-moe/src/imma_repack.hip` | `imma_u8_c64_souter_smemb_n8_1_kernel<FIXED_FULL>`（128T 4-Cluster, 2,080 B SMEM XOR swizzle, 0-shfl, 0-atomic, V=28/29）覆盖 U8 Dense `rows ∈ [3..8]`，`HERD_MUSA_U8_DENSE_R8_SMEMB` 默认 **ON**；真机实测 `b4_mix +0.65`, `b8_288 +0.68 tok/s`，`b4 st1 -128 µs`, `b8 st0 -173 µs`（0-ULP） | `musa_wave_x39_u8_r8_smemb_test.py` **6/6 PASS** |
| **X39-1b** | `features/grouped-moe/src/imma_repack.{hpp,hip}`, `seams.cpp` | Native IMMA GR `rows ∈ [2..8]`：`imma_gr_down_imma_r8_kernel` (V=33), `imma_gr_up_gate_mean_imma_r8_kernel` (V=33/34), `imma_gr_finish_up_imma_r8_kernel` (V=57 2C)；`HERD_MUSA_GR_R8_IMMA_FUSE_FINISH` 默认 `2`、`GR_R8_IMMA_DOWN` 默认 OFF、`GR_R16_IMMA_UP` 默认 OFF。真机隔离结果：`rows ∈ [2..4]` 回退（`b2 -5.49`, `b4 -7.34`），`rows=8` 大赢（`+3.39 tok/s`, `-688 µs st0`）⇒ **默认门槛须收窄至 `rn >= 5` 且 `FUSE_FINISH` 改 `0`**（见 §7.17.3 待做项） | `musa_wave_x39_gr_r8_imma_test.py` **8/8 PASS** |
| **X39-2** | `features/grouped-moe/src/musa_fast_dflash2.hip` | FastDF2 4 个融合 Quant 核（V=26/28/30/36, SMEM=1076 B 4C）+ `SharedWeights` 零复制异步双槽 API；修复 `cudaEventSynchronize`/`cudaStreamSynchronize` 错误路径 `cudaGetLastError()` 与 `bind_head` 共享权重防越界 | `musa_wave_x39_fast_df2_fuse_shared_test.py` **5/5 PASS** |
| **X40-2c** | `features/grouped-moe/src/imma_u4_experts.hip` | U4 Dense `rows ∈ [3..8]` 复用到 `souter_decode_n8_kernel<1, FIXED>`（V=33/34 4C），`HERD_MUSA_U4_DENSE_R8_SOUTER` 模式 `1`（默认 ON，覆盖 `n_pad > 4096`）；真机 `b4_mix +1.54 tok/s`（`beat -117 µs`），`mode=2` 全小矩阵反而负收益 | `musa_wave_x40_u4_r8_souter_test.py` **5/5 PASS** |
| **X40-2b** | `features/leapquant-v3/src/{gdn_leap.hip,seams_qwen4.cpp}` | GDN 单序列 `FIXED_ROWS ∈ {5..8}`（`HERD_MUSA_GDN_FP16_FIXED_R8` 默认 ON）；单流融合 conv `r8` 弱符号 `herd_imma_gdn_mixed2_conv_gates_r8`（`HERD_MUSA_GDN_FUSE_CONV_R8` 默认 ON）；真机 `b8_288 +2.30 / +2.60 tok/s`（0-ULP） | `musa_wave_x40_gdn_r8_cliff_test.py` **7/7 PASS** |
| **X40-2a** | `features/grouped-moe/src/{imma_repack.{hpp,hip},seams.cpp}` | 192-CTA 单序列融合 conv `imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel`（支持 `rows ∈ [5..8]`, `ba` 行串行 LPT 搭车） | `musa_wave_x40_gdn_conv_r8_test.py` **4/4 PASS** |
| **X41-A** | `features/turboquant-kv/src/qsa_fp16_musa.hip`, `cmake/musa/musa_gemm_fallback.cu` | **根治 `QSA_FP16_KV=1` MUSA Graph 非确定性**：① `fp16_reduce16_sum_strided` 无循环 0-ULP 展开；② `ov_fp16_scan_core` 的 `if (tid < 8)` 后补显式 `__syncthreads()`；③ `fp16_decode_split_outer_cta` 线性 CTA 双射重解码使全 5 个扫描核 `split` 居最外波轴（Wave 0 全满长、短尾落末波，消灭 `split_victim == split_short - 16` 同 MP 补位）；④ fail-closed `HERD_MUSA_QSA_FP16_SCAN_2CTA`（默认 OFF）2-CTA 别名核；⑤ `musa_gemm_fallback.cu` `ScratchPool` capture fail-closed | `musa_wave_x41_qsa_fp16_det_test.py` **7/7 PASS**；`x35a`/`x8d` 16/16 PASS |
| **X41-B** | `features/grouped-moe/src/imma_repack.hip` | `imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<R>` 与 `r8_kernel` 移植 X20-C 行串行 `do_ba` 单累加器 + 32-bit `load_x_bounded` 索引 + X32-A 单操作数 `+R(kt)/+R(tid)` + 中间 memory fence + `w_nxt` 1-deep 预取，消除 136 B Local-Spill（`V=124`） | `musa_wave_x41_gdn_slc_0spill_test.py` **3/3 PASS**（16/16 mutants；`x17b`+`x40` 8/8 PASS） |
| **X41-C1** | `features/grouped-moe/src/imma_u4_experts.hip` | U4 `subr4` GU 慢路径去 `g_next` 4V 双缓冲 + `+R` 栅栏，压至 `V<=48` 4C；新增平行 1-Pass `imma_u4_moe_decode_down_fw256_dedup_subr4_1p_r16_preq_kernel`（2,704 B SMEM, 2 barriers 零重载，`HERD_MUSA_MOE_R16_SUBR4_DN1P` 默认 OFF）；新增 fail-closed `HERD_MUSA_MOE_R16_SH_IMMA1X`（默认 OFF，1× Shared IMMA 消除 4× 重读）；`imma_u4_shared_gate_up_swiglu_kernel` 对齐 `sigmoidf_fast` | `musa_wave_x41_u4_subr4_4c_test.py` **PASS** |
| **X41-C2** | `features/grouped-moe/src/imma_u4_experts.hip` | `U3_g256 kSubR=4` Routed-ONLY 4-Cluster 双新核 `imma_u3_moe_decode_{gu_sk2,down_fw256}_dedup_subr4_r16*`（SMEM `<=2,240 B`）+ `u3_dp12_u4_r4`/`u3_stream128_u4_r4_lean`；独立 1× Shared IMMA 通道（32 CTA GU + `u4_quant_h512` + 128 CTA `souter_decode_n8<2>` DOWN），消除 B=16 U3 Shared 8× 重读（246 MB/beat）；`HERD_MUSA_U3_MOE_R16_SUBR4` 默认 **ON** | `musa_wave_x41_u3_subr4_4c_test.py` **7/7 PASS**（21/21 mutants） |
| **X41-D** | `features/grouped-moe/src/seams.cpp` | ① 按层原量化 `bpw <= 3.5` 自适应 `HERD_MUSA_U3_EXPERTS=auto|AUTO`（保留原 `u3_experts_on`/`main_only` IIFE 与 `blk.40` 锁 U4）；② B=2 `wlen>=2` 合并草稿修复：新增 `sym_pp_draft_rows2_step0_fused_argmax` (`'DRW6' 0x44525736`) 与 `sym_pp_draft_rows2_2step_dev_embed_argmax` (`'DRW5' 0x44525735`)，解除 `wlen==2` 硬锁支持 `kept_cur ∈ {2,3}`、补 `kept_cur < wlen` 截断 `defer_st1` + `on_keep_truncate`、修两处早退 `hn_[0]` 恢复按 `drw2_kept` 索引；③ `lin_raw` `g_pending_ph128` Poka-Yoke fail-closed `abort()` | `musa_wave_x41_u3_auto_and_b2_wlen3_test.py` **8/8 PASS**（19/19 mutants） |
| **X41-E** | `features/leapquant-v3/src/seams_qwen4.cpp` | `HERD_MUSA_GDN_VSPLIT_WO=2` 改为 `stderr + std::abort()`（防 `mp_21` 512T 27-barrier 硬件死锁），同步 `cdm14`/`m10q3` 测试锁 | `musa_wave_x41_gdn_vsplit_failclosed_test.py` **4/4 PASS**（15/15 mutants） |
| **X42-A** | `features/grouped-moe/src/musa_sym_pp.{hpp,hip}` | 新增 4 个 `dev`-aware 单/双卡安全接口 `sym_pp_stage_drw2b_hptrs16_dev` / `sym_pp_drw2b_combo_{begin,stage16}_dev` / `sym_pp_draft_picks_buf_dev`（不依赖 `sym_pp_is_ready()`、2×2 设备槽完全隔离、`atexit` 幂等清理、单卡 `cudaSetDevice(1)` 失败仍清 `d=0`）；零改动既有双卡字段与函数 | 既有双卡锁 `x21c`/`x35b`/`cdm11`/`m4e1` **26/26 PASS**；`sym_pp_contract` PASS |
| **X42-B** | `features/grouped-moe/src/seams.cpp` | 单卡 Whole-Pass Seam（`!split_ && !next_`，`'SGP\0/ ' 0x53475000` 独立 LRU 图命名空间、40 层 `g_allow_defer_moe_combine`、U3 fused argmax）与单卡 U3 装机瘦身（`stage_mib 0→1`, `prompt_batch>256→256`）；`musa_fill_expert_cache` 保留 `default_res=2400` 并新增单卡 U3 自适应地板 `512/640 MiB`；`HERD_MUSA_SINGLE_GPU_FAST` / `HERD_MUSA_SINGLE_GPU_TRIM_PROMPT` 默认 ON | `musa_wave_x42_single_gpu_fastpath_test.py`（r1 PASS；部分 harness 待收口）；`x35a/x8d/x41_qsa_fp16_det` 16/16 PASS |

#### 7.17.2 真机定音实测（远端 `2× MTT S80`，`build/musa-mp21/upstream/strata-poly` MD5 `69b24208b3668b6058e81ea3a213e14c`）

> 远端收尾 `check_p2p` 实测双卡洁净 `free=14196/16335 MiB`、`enablePeer` 正常、无残留进程。

1. **`UD-IQ2_M` B=16 切 `HERD_MUSA_U3_EXPERTS=main`（实测 `split=22`, `QSA_FP16_KV=0`, `B16_TRUE_R16=1`）**：
   - 加载从 54.56 s 降至 **35.10 s**（快 19.5 s）；
   - 显存：GPU0 `22 U3` free **`5,139 MiB`**、GPU1 `18 U3 + 1 U4` free **`5,420 MiB`**；
   - **`b16_288 = 304.75 tok/s`（较 U4 `284.99` 增 `+19.76 tok/s` / `+6.9%`）**，`acc_pct = 72.06%`（反升 `+3.88pp`），`st0/st1/beat = 35.5/33.5/38.6 ms`。
   - **战略定音**：`UD-IQ2_M` 切 U3 几乎无损且大赢，Wave X41 `U3_EXPERTS=auto` + U3 `kSubR=4` + 1× Shared + `QSA_FP16_KV=1` 修复后的上限极高。
2. **Wave X39+X40 隔离 A/B（`Q4_K_XL`, `split=22`, 全 0-ULP）**：
   - `U8_DENSE_R8_SMEMB=1`（保持默认 ON）：`b4_mix +0.65`, `b8_288 +0.68 tok/s`；
   - `U4_DENSE_R8_SOUTER=1`（默认 `mode=1` 正确）：`b4_mix +1.54`（`beat -117 µs`）；
   - `GDN_FP16_FIXED_R8=1`（保持默认 ON）：`b8_288 +2.30`；
   - `GDN_FUSE_CONV_R8=1`（保持默认 ON）：`b8_288 +2.60`；
   - `GR_R8_IMMA=1` 唯一下行：`b2_288 -5.49`, `b4_mix -7.34`，`b8_288 +3.39`（`st0 -688 µs`）⇒ **需收窄门槛至 `rn >= 5` 且 `FUSE_FINISH` 默认 `0`**。
3. **B=2 零代码探针 `HERD_MUSA_ROUTER_PREQ_4C`**：
   - `b2_288`：`0` 胜 `+0.64 tok/s`（`st0 -149 µs`）；`b4_mix`：`1` 胜 `+1.00`；`b8_288`：`1` 胜 `+1.17` ⇒ `rows == 2` 走内联 `fast_rN<2>` 更优，`preq_4c` 下限应从 `rows > 1` 调为 `rows >= 3`。
4. **单卡 `DP=2` 真机证伪（重大战略纠偏）**：
   - 16 GiB MTT S80 物理显存 16,335 MiB，MUSA 驱动上下文固定占 **2,139 MiB** ⇒ 单卡初始可用仅 **14,196 MiB**；
   - 即便 `--no-draft` + `prompt-batch=64/128` + `RESERVE=256` 勉强装机（`38 U3 + 2 native`, free 516 MiB），单卡仅 `28.5 tok/s`、双卡 `DP=2` 合计 `57.29 tok/s`，远低于双卡 PP2 B=2 的 `128.51 tok/s`；开 MTP 则 `33 U3 + 8 native` + Graph 全掉光（269 dropped）退化至 `37.16 tok/s`；`B=4/B=8` 单卡 OOM / SIGSEGV；
   - **结论：16 GiB 双 MTT S80 上 `DP=2` 是死胡同，双卡 PP2 Tik-Tok（每卡余 5.1–5.4 GiB、0 native 降级、0 Graph drop）是唯一正道。单卡高速通道仅保留在 `<18 GiB` 单卡场景或作为 Phase 1 资产。**

#### 7.17.3 待做项（下次接手立即执行）

1. **Wave X43（0-Barrier 原生 IMMA `PerHead128` WO 核，解锁 B=16 30 GDN + 10 QSA）**：完整蓝图与 verbatim 锚点已在 2026-12-16 晚侦察锁定（`imma_u4_experts.hip` `imma_u4_c64_perhead128_souter_imma_n8_kernel` 单基址 + 7-ADD 无溢出 `w_sum8` + 1× `imma_u8_m16n8k16` 广播 `wsum_kt` + per-kt exact `fmaf`；修 `gdn_leap.hip` `head32_512_musa_kernel` 在 `USE_SEQS && WRITE_PH128` 下的 `out_p` 与 `first, ph128_total_rows` 漏传 Bug；放宽 `seams_qwen4.cpp` / `seams_cuda.cpp` `n <= 16`）。
2. **真机定音调优（一行红利）**：`seams.cpp:4184` `r8_imma_ok` 改为 `rn >= 5` + `imma_repack.hip:18086` `FUSE_FINISH` 默认 `0`；`imma_repack.hip:15711` `preq_4c` 改为 `rows >= 3`。
3. **远端 Wave X41/X42 全套增量编链 + ELF 审计 + 真机 A/B**：仅 rsync 已静止的 Wave X41 6 文件（勿覆盖在写文件），`time ninja -C build/musa-mp21 strata-poly`，审计新核 `V/SMEM/PRIV`，实测 `QSA_FP16_KV=1` 连续 3 次 `b16_288` 确定性与 `U3_EXPERTS=auto` + `U3_MOE_R16_SUBR4=1` + `MOE_R16_SUBR4_DN1P` / `MOE_R16_SH_IMMA1X` + B=2 `--window 3` `DRW2_M2` 收益。
4. **测试收口**：`features/grouped-moe/tests/musa_wave_x42_single_gpu_fastpath_test.py` 的 harness 与 `musa_wave_x41_u3_auto_and_b2_wlen3_test.py` 白名单已补齐并 8/8 PASS；`musa_wave_x42_single_gpu_fastpath_test.py` 4 项 harness（如 `row` 只读）待修；`musa_wave_gr_r8` 默认 `FUSE_FINISH=0` 与 `rn>=5` 需同步更新 `x39_gr_r8_imma_test.py`；`x31c`/`x32b` `preq_4c` 下限需同步。
5. **Wave X41-C1/C2 真机 A/B 与默认值转正**：`MOE_R16_SUBR4_DN1P` 与 `MOE_R16_SH_IMMA1X` 当前默认 OFF，待真机验证正收益后决定默认；`QSA_FP16_KV=1` 待 2000 轮 Probe 6 同长+异长混批 0 差异定音后考虑解禁默认。
## 7.18 ROCm / RX 6800（`gfx1030`）分支进度快照（2026-12-16）

本工作树：`/home/kunweiz/PolyStrataHerd-rocm`（git worktree，分支 `rocm`，基线 `6a6be9e`），目标远端测试机 `172.24.26.71`（多张 RX 6800，`gfx1030`）。`third_party/upstream` 保持 `0` 行脏改动。

### 7.18.1 已落盘构建与运行基础（Wave R0–R20）

- **CMake 预设**：新增 `rocm-gfx1030` 配置预设与 `rocm-gfx1030-tests` 构建预设；`CMakeLists.txt` 接受 `HERD_ROCM_BUILD` 并校验与 `HERD_CPU_REFERENCE` 互斥；`CMakePresets.json` 指定 `CMAKE_HIP_ARCHITECTURES=gfx1030`、`STRATA_ENABLE_HIP=ON`、`HERD_SAW_ENABLE_HIP=ON`、`HERD_LEAPQUANT_HIP_REFERENCE=ON`。
- **HIP 兼容头**：`features/grouped-moe/src/herd_rocm_compat.cuh`（跨 MUSA/HIP 的 `HERD_KEEP_REG_*`、`HERD_DEVICE_FENCE_SLC()`、`HERD_GLOBAL_PTR(T)` 宏）。
- **ROCm HIP 端口与优化**（均已写入本工作树，相对 `6a6be9e` 的修改）：
  - `features/grouped-moe/src/{imma_repack,imma_u4_experts,imma_gr_u4_asym,musa_sym_tp2,musa_sym_pp}.{hip,hpp}`、`features/grouped-moe/src/seams.cpp`、`grouped.{hip,hpp}`、`epilogue.cuh`；
  - `features/leapquant-v3/src/{gdn_leap.hip,seams_qwen4.cpp,seams.cpp}` 与 `include/leapquant/gdn_leap_gpu.hpp`；
  - `features/turboquant-kv/src/{qsa_fp16_musa.hip,qwen4_hip.cpp,qwen4_hip.hpp,seams.cpp}`；
  - `features/batch-copy-draft/src/seams.cpp`：`STRATA_USE_HIP` 下新增三路互斥的 `batch_mtp` 判定 `rocm_sym_tp2_batch_mtp_enabled` / `rocm_sym_pp_batch_mtp_enabled` / `rocm_sym_tp3_batch_mtp_enabled`，并在 `open_engine()` 中保护 `HERD_ROCM_SYM_TP2`/`HERD_ROCM_SYM_PP`/`HERD_ROCM_SYM_TP3`。
- **Wave R19/R20 历史实测（`.71` 双 RX 6800，`HIP_VISIBLE_DEVICES=0,2`）**：
  - 2 流 `B2_R20_SYMPP2_AUTO`：`328.2 / 330.1 tok/s`（`beat=5.262 ms`，`acc=73.47%`）；
  - 2 流 `B2_PP2_S22_W4_MTP2`（`--layer-split 22 --window 4 --draft-vocab 32768`，`B2_HYBRID_MAX_WLEN=4, B2_MTP_STEPS=2`）：`332.5 / 334.7 tok/s`（`beat=5.793 ms`，16/16 greedy token 与 `B2_TP2_FP16` 一致，累计较 287.6 tok/s 基线 `+16.4%`）；
  - 8 流 `B8_R20_TP2_FP16`：`764.8 / 782.9 tok/s`（较 Wave R19 `799.2` 回退 `-16.3 tok/s`）；`B8_R20_TP2_I8G64`：`736.7 / 770.0 tok/s`；
  - 2 流对照 `B2_R20_TP2_FP16`：`299.8 / 311.1 tok/s`（`beat=11.014 ms`）。
- **本地 QA 测试（已落盘）**：`rocm_wave_r19_pp2_rocm_mvp_test.py`、`rocm_wave_r20_pp2_b2_mtp_bridge_test.py`、`rocm_wave_r20_wo_r16_and_i8_amax_test.py`、`rocm_wave_r20_mixed_r16_singleload_test.py` 等共 55 个 `rocm_wave_r*.py`。

### 7.18.2 Wave R21 落盘进度（2026-12-16 15:30）

|切片|落盘状态|文件|
|---|---|---|
|**R21-A** ROCm `FastDFlash2` 接口|**部分落盘**：头文件已落盘（双平台公开 ABI + 非 MUSA/HIP inline stub）；`.hip` 实现尚未落盘|`features/grouped-moe/src/musa_fast_dflash2.hpp`；测试 `rocm_wave_r21a_fast_df2_gguf_test.py`|
|**R21-B** TP3 几何内核解锁|**已落盘 5 文件**：QSA `fp16_gqa_valid` 泛化到 `(6,1)/(4,2)` 等非 8 GQA；`q4_prep_fp16_heads_ok` 开放四组头数；Router `parity_rank >= 16` 支持 `(out_id % world) == rem`（`world=3, rem=0/1/2`），`<16` 保持原行为；PerHead128 `n_in ∈ [1024,2048]`（256 对齐）与 `4096`；`seams_qwen4.cpp` HIP 路径扩展|`features/turboquant-kv/src/{qsa_fp16_musa.hip,qwen4_hip.cpp}`、`features/grouped-moe/src/{imma_repack.hip,imma_u4_experts.hip}`、`features/leapquant-v3/src/seams_qwen4.cpp`；测试 `rocm_wave_r21b_tp3_geometry_kernels_test.py`|
|**R21-C** 3×RX 6800 `Sym-TP3` 运行时|**已落盘**：Coherent-Host Direct All-to-All（`hipHostMalloc(Portable|Mapped|Coherent)` + `hipHostGetDevicePointer`，0 跨卡 `hipMemcpyPeer`）、2 线程持久化 PeerWorker、严格 `(v0+v1)+v2` 0-ULP 归约核、2-Bank Split-Phase Ping-Pong 非阻塞 Push/WaitReduce 核、3 路 LM-Head 归约与 Mod-3 专家过滤；环境变量 `HERD_ROCM_SYM_TP3`（默认 OFF，fail-closed）、`HERD_ROCM_SYM_TP3_AR_FMT`（`fp16` 默认 / `i8g256`）、`HERD_ROCM_SYM_TP3_PINGPONG`（默认 ON）|`features/grouped-moe/src/musa_sym_tp3.hpp`（443 行）、`musa_sym_tp3.hip`（2951 行）；测试 `rocm_wave_r21c_sym_tp3_runtime_test.py`；`features/grouped-moe/CMakeLists.txt` 已加入 `src/musa_sym_tp3.hip`|

- R21-C 说明（据本轮交接记录）：`hipcc -O3 -std=c++20 --offload-arch=gfx1030 -Wall -Wextra -Werror` 编译通过；27 个 `gfx1030` 设备核 `VGPR <= 63`、`vgpr_spill == 0`、`priv == 0`、`flat == 0`；MUSA 预处理视图 0 字节。
- `features/grouped-moe/src/seams.cpp` 目前**尚未**引用 `musa_sym_tp3` / `HERD_ROCM_SYM_TP3` / `HERD_ROCM_DFLASH2_GGUF`（Wave R22 总装未开始）。
- R21-A `musa_fast_dflash2.hip` 与 R21 三套测试的最终运行状态尚未由本快照核实，接手时需先核查测试结果与遗漏项。

### 7.18.3 下次接手优先项

1. 补完 **R21-A** 的 `features/grouped-moe/src/musa_fast_dflash2.hip`（ROCm 移植 + 原生 GGUF v3 加载 + 双槽共享权重 + 异步 `draft_launch/draft_finish`），并加入 `features/grouped-moe/CMakeLists.txt` 的 `HIP_SOURCES`。
2. 运行并收口 Wave R21 三套测试（`rocm_wave_r21a_fast_df2_gguf_test.py`、`rocm_wave_r21b_tp3_geometry_kernels_test.py`、`rocm_wave_r21c_sym_tp3_runtime_test.py`）。
3. 推进 **Wave R22 总装**：在 `seams.cpp` 接入 `HERD_ROCM_SYM_TP3`（3 卡非均匀几何、词表三切片 `82816/82816/82688`、`eid % 3` 专家过滤、Rank 2 跳过 Shared、2-Bank Ping-Pong 与 DFlash-2 GGUF 双槽），并在 `.71` 3×RX 6800 上做实机编译与验收。
4. 复核 Wave R20 8 流 `B8_R20_TP2_FP16` 相对 R19 的 `-16.3 tok/s` 回退来源（`wo R=16` 单发 / `MoE GU` 1-pass / 环境热态）。

## 7.19 eh Pad 修复、512 首跑与 ELF 审计账本（2026-12-17）

> 本节为 2026-12-17 结算账本：记录二进制谱系、eh Pad 根因与修复落点、短门/warmup 证据、512 首跑计数与失败判定、ELF 两层结论、本地门禁与未决项。**不得把本节读成 512 通过或 ELF 全表通过**：512 性能门与逐 token 一致性均失败，ELF 工具官方重跑已结算（PASS1 RC=0 对账 1162 一致；PASS2 RC=1 系真实红项非提取失败），全表两层债务仍在。`third_party/upstream` 保持 0 脏行。

### 7.19.1 二进制谱系与 eh 根因/修复落点

二进制谱系（按时间顺序）：

- `a3ed7ee4cbb5f8a7baf8a7386e8524ce`
- → `2ea9cb680ea5256a0bd69be638e2185f`（sym_cleanup 幂等）
- → `d5c18a743b09d8e578cf101350319bc9`（draft-rows device guard，仍崩）
- → `097d6435bb5b3b27bf80dc05fc761bf6`（eh_concat MUSA 注册补 `Pad::compiler`）

远端当前二进制：`build/musa-mp21/upstream/strata-poly` md5 `097d6435bb5b3b27bf80dc05fc761bf6`；`seams.cpp` md5 `19138b8e951ba37224b9aad0d27be066`。eh 注册在 `seams.cpp:15358`（HIP）与 `seams.cpp:15362`（非 HIP）两处均为 `Pad::compiler`。修复落点要点：eh_concat 在 MUSA 侧的 seam 注册补齐 `Pad::compiler`；`hook_pad.hpp` 做归一；未知/不匹配的 hook pad 走 fail-closed（具名拒绝/`abort`，不静默 no-op）。本节只记落点，具体实现以源码为准。

### 7.19.2 短门 / warmup 证据

- `--batch-mtp` prompt8 短门 PASS：输出 `[332,1892,32961,56539,318,87,4830,2764]`，`rc=0`。
- warmup16 PASS：输出 `[539,1510,35126,74794,2318,63,681,1542]`，`rc=0`。
- 两门日志均无 `incompatible hook pad`。

### 7.19.3 512 首跑：计数完整但性能门与一致性失败

口径：`split=22`、`--lookup 0`、模型 `Q4_K_XL`、二进制 `097d6435bb5b3b27bf80dc05fc761bf6`，两臂（MTP / NoDraft）`rc=0`。

**计数完整性（完成）**：`COMPLETE_COUNTS=[512,512,512]`，`CLIENT_INTERVALS` 的 `n=[511,511,511]`（单流与双流每槽均齐）。

**速率（失败判定）**：

|臂|单流|双流每槽|双流合计 tps2|
|---|---|---|---|
|MTP|`68.78 tok/s`|`60.30 / 71.26 tok/s`|`120.59132466734835`|
|NoDraft|`53.39 tok/s`|`45.48 / 48.49 tok/s`|`90.86764490885368`|

双流每流均 < 100 tok/s，**性能门失败**。不得写成 512 性能通过。

**逐 token 一致性（失败）**：`FULL_MATCH=[(512,512,7),(512,512,29),(512,512,4)]`，三段均分叉。首差记录（`idx` 为首差位置）：

- solo：`idx 7`，MTP `271` vs ND `8242`，上下文 `[550,30784,1622|271/8242,4841/271,264/12]`。
- b2slot0：`idx 29`，MTP `16705` vs ND `43077`，上下文 `[56,6457,4337|16705/43077,63,321/34282]`。
- b2slot1：`idx 4`，MTP `2081` vs ND `1510`，上下文 `[2081,25,264|2081/1510,421/2852,7748/63]`（窗口起点按 `max(0,d-3)` 截取）。

**P2P 与 dmesg**：P2P 跑后双卡 `14196/16335`、`enablePeer 0`、无残留进程。但 dmesg 在 **Thu Dec 17 11:13:18-19 2026** 新增 WARNING `find_vma`/rwsem 簇（`strata-poly/92762`）与 mtgpu 调用栈——记为**运行窗口内新增 WARNING**；机器未挂、未硬复位。**不得写 dmesg 全洁净。**

**512 证据文件（远端）**：

|文件|sha256|
|---|---|
|`/tmp/herd512_r4/run.log`|`73c5ef587175cdf44bfa0d597bb9c341d30b3190cc3600e3e7a0db78bf9eeab3`|
|`/tmp/herd512_r4/operandsmtp.json`|`a7da9d727bd3f9318fe99d4ad2a66f8ff88f879f15b1fa689971c48e1b2b6a6a`|
|`/tmp/herd512_r4/operandsnd.json`|`87c539402d509db709e77823513af6dfc067d7470eafe35f7281d3f7c30fb03b`|

脚本 md5：`full512.py` `35f0932d975a0324853921cbf78f8281`、`operandscheck.py` `c7a055f8176b2c2a4fe1b19a9289e13d`、`arms.py` `0ac162bc8288620cc69a12266a69dd7a`。

判定汇总：512 首跑仅证明计数/完整口径跑通且进程干净退出；**性能门失败（双流每流 <100）且 `FULL_MATCH` 三段分叉，一致性失败**。本节不声称 512 通过。

### 7.19.4 ELF 两层结论

**官方工具（官方重跑已结算）**：单文件 rsync 同步 `tools/elf_note_audit.py` 后，远端工具 md5 由 pre `d90369abdc9950b071c0d86d3a74ee33` 变为 post `faa6e700c8b080748845254da9b48fc1`（与本地一致），远端二进制 md5 `097d6435bb5b3b27bf80dc05fc761bf6`（同 §7.19.1）；`find` 恰 5 对象（`decode.cu.o`、`gdn_leap.cu.o`、`attention_overhaul.hip.o`、`qsa_fp16_musa.hip.o`、`saw4.hip.o`，短名全异）。PASS1（无 `--audit`，写 `/tmp/elf_audit_ehpad_official.json`）：RC=0，顶层键 `attention_overhaul/decode/gdn_leap/qsa_fp16_musa/saw4`，分对象计数 `decode` 828、`saw4` 30、`attention_overhaul` 94、`qsa_fp16_musa` 23、`gdn_leap` 187，总计 1162，与只读复核基数逐项一致。PASS2（带 `--audit`）：RC=1 由 `AUDIT_FAIL` 227 行触发（PRIV22/SMEM141/ATOM64）；`AUDIT_VGPR_CLIFF` 42 行、`VGPR_UNKNOWN` 890 行（不判失败）为并列债务行，不计入 227；RC=1 系全表红项真实存在，不是提取失败，不得写成提取通过/全绿。历史口径保留：修复前两遍退出码均为 2，报错 `decoded payload contains no kernel records; structure: int(0)`，JSON 为 `{}`；根因 `MTGPU\x00` 后有 2 字节 `0x00` 对齐填充（`00 00 82 ad "mtgpu.kernels"...`），`find_payload` 未跳填充，解码器把 `0x00` 当 fixint 0。

**只读复核（跳 2 字节，复用工具 decode/normalize/audit，未改工具源码）**：JSON `/tmp/elf_audit_ehpad.json` 共 1162 核，顶层键 `attention_overhaul/decode/gdn_leap/qsa_fp16_musa/saw4`。消费者 `cdm15d --elf-json` 退出码 0，输出 `[PASS] Wave CDM-15D ELF audit passed (all U3 target kernels <=64 VGPR, 0 priv, 0 atom, <=3072 B SMEM)`——该 PASS **仅覆盖 U3 target kernels 窄范围**，不外推全表。

**Tier-1（目标族硬门）**：

- EH 五核硬过且 `VGPR<=40`（VGPR/SMEM/priv/atom）：
  - `eh_concat_compact_4096`：39/596/0/0
  - `dptrs`：40/596/0/0
  - `ptrs`：39/596/0/0
  - `eh_concat_ptrs`：20/564/0/0
  - `eh_concat_dptrs`：21/564/0/0
- GDN conv 共 36 核，硬违规 0；`VGPR>64` 共 22 核。
- GR prequant 正则族共 73 核，硬违规 0；`VGPR>64` 共 9 核。另注 `imma_gr_fused_prep_down_64cta_rN` 8 核 VGPR 75–82，其中 4 核 `SMEM=4724>3072` 为硬违规——该族不属于 GR prequant 正则族计数，单列。

**Tier-2 全表债务（只读复核 JSON）**：合计 1162 核；`PRIV!=0` 共 22、`SMEM>3072` 共 141、`ATOM!=0` 共 64、VGPR 超已知线程块 cliff 共 42、`VGPR_UNKNOWN` 共 890、笼统 `VGPR>64` 共 377。分对象：

|对象|核数|priv/smem/atom/cliff_over/unknown|vgprGT64|VGPR 范围或 max|
|---|---|---|---|---|
|decode|828|2/67/5/38/628|202|0–155|
|saw4|30|1/0/0/0/30|7|max 125|
|attention_overhaul|94|8/21/9/0/81|54|max 180|
|qsa_fp16_musa|23|硬全过；unknown 22|0|max 60|
|gdn_leap|187|11/53/50/4/129|114|max 254|

历史对账一句：`head32_512` 多实例破 124 档（`189/248 SMEM8012`、137 atom1）、decode `dedup_subr2_r16` 相关 VGPR 71–124/SMEM 4256、FastDF2 legacy `topk16_part` SMEM 4148 仍在表。

**结论**：Tier-1 目标族（EH/GDN conv/GR prequant 正则族）硬门通过（`fused_prep_down_64cta` 单列族除外）；**Tier-2 全表仍有大量 priv/smem/atom/cliff/unknown 债务，不得声称全表 `<=64` 或零原子。**

### 7.19.5 本地门禁与 upstream 0

外层复跑结果（本节落盘时点）：`tools/verify_modules.py` 21/21 PASS；`musa_wave_ehconcat_crash_falsify_test.py` 20 OK；`tools/test_elf_note_audit.py` 30 tests OK（预填充修复前曾记 19，为其子集计数）；`draft_rows_device_guard` 8 OK；`sym_cleanup` 11 OK（`skipped=1`）；`upstream_dirty=0`；HEAD `9c84c1f`。工作树 `changed_total=39`（含本轮多域改动；本节只列相关文件，不列全量）。

### 7.19.6 未决项

1. **512 一致性定性与最小确定性阶梯**：`FULL_MATCH` 三段分叉（solo `idx7`、b2slot0 `idx29`、b2slot1 `idx4`）原文不变。最小确定性阶梯已结算（二进制 `097d6435bb5b3b27bf80dc05fc761bf6`，`--layer-split 22 --kv q8_0 --max-context 4096 --batch 8 --lookup 0`，warmup16 的 16-token prompt，GEN 64，每次独立进程含载模）：L1（MTP 两次）与 L2（ND 两次）各自同配置两次 64-token 逐 token identical，四次均 `ENGINE_RC=0`、`READY_OK`、DONE 64、P2P 前后 `{0:[14196,16335],1:[14196,16335]}`；L3 交叉 MTP vs ND 首差 `idx14`（MTP 321 vs ND 2842，前缀前14 token一致），结论为确定性路径差（deterministic path difference），不是任一臂非确定、也不是双非确定；本 `idx14` 是 warmup16-prompt 上的新交叉首差，不得混写成 512 首差已变化。近并列翻转 vs 路径算错 logits 仍未定性，须 top2 采样分开取证；不得由本阶梯推出根因已明或 512 一致性通过。双流每流 <100 的性能门亦未过，目标仍未完成。后续推进见 §7.20.2 top2 诊断集成首轮：成对 margin 未取得，MTP 采样行根因未定，采样器缺陷待修。
2. **ELF 工具官方重跑已结算、全表债务仍在**：单文件 rsync 同步 `tools/elf_note_audit.py`（远端 post md5 `faa6e700c8b080748845254da9b48fc1`，与本地一致）后官方重跑已结算——PASS1（无 `--audit`，`/tmp/elf_audit_ehpad_official.json`）RC=0、总计 1162 与只读复核逐项一致；PASS2（带 `--audit`）RC=1 系 `AUDIT_FAIL` 227 行等真实红项，非提取失败；消费者窄范围 PASS 仍仅覆盖 U3 target kernels，不得外推全表。修复前退出码 2 / `int(0)` 仅作历史口径保留；Tier-2 全表债务（PRIV22/SMEM141/ATOM64 等）仍未清零。后续推进见 §7.20.4 本地落盘改动：ELF `raw_keys` 观测项待重同步至远端后与新二进制对账。
3. **DF2 beat loop**：DFlash-2 相关 beat 回路问题未决，须按独立证据链处理，不得与本节 512 计数完整性混报。
4. **目标仍未完成**：512 性能门、512 一致性、ELF 全表债务三项均未达标；本节为如实账本，不是交付通过声明。任何 opt-in 开关的默认开启建议，必须等待对应真机证据与门禁，不得由本节推出。

## 7.20 top2 诊断集成首轮与本地落盘结算账本（2026-12-17）

> 本节为 2026-12-17 结算账本：登记远端 top2 集成首轮已结算证据、其余本地落盘改动与测试侧状态。**结算边界**：本节所有数字以任务给定已结算证据为准，不得改数；未验证项不写成完成；旧基线 `097d6435bb5b3b27bf80dc05fc761bf6` 不变，512 判定与 ELF 两层口径仍以 §7.19.3 / §7.19.4 原文为准，本节只引用、不改写。新二进制 `e405c8bdbe106224dd200944942c7761` 仅含 top2 诊断版 `seams.cpp`（单文件同步 + 单 ninja 重链），不代表其余四源文件已同步或已重链。**下列结论一律不得写入本节或由本节推出**：B=2 每流达标、ELF 全表清零、`priv=0` 已达成、`atom` 已降、top2 根因已定、DF2 双流可用、`m10v` 已对齐、Wave 全绿。`m10v` 只能记「待核」。

### 7.20.1 二进制谱系补记

在 §7.19.1 谱系末尾补记一行（§7.19.1 原文保留，不改）：

- → `e405c8bdbe106224dd200944942c7761`（仅 `seams.cpp` 单文件同步 + 单 ninja 重链，含 top2 诊断；旧基线 `097d6435bb5b3b27bf80dc05fc761bf6` 不变）
- → `663e631122067c70ae2d8db386cf2145`（第二集成轮：单文件组同步 + 恰一次 ninja，`BUILD_RC=0`；同步前 `seams.cpp` 仍为 `95be1f2df4d94d95c515efc7cf5ef46b` 未动——第二轮 ELF 新总数对账见 §7.21.2）
- → `1d1c4825634fc78dd0b3492264cda591`（含 sampler 修复 `seams.cpp` `5f68e62e0666f8bc2728e70020dbada2`；不含 D1 `imma_u4_experts.hip` `c0bef1ddc710bdce0b861e4aa29be399`/DF2 拍环；POS30 鉴别、draftvocab512 与 ELF Step0 见 §7.22）

远端当前二进制：`build/musa-mp21/upstream/strata-poly` md5 现写 `e405c8bdbe106224dd200944942c7761`；top2 诊断版 `seams.cpp` md5 `95be1f2df4d94d95c515efc7cf5ef46b`。其余四源文件（GR R4 融合退役 `imma_repack.hip`、QSA 两段式 + `s_args` 停放 `attention_overhaul.hip`、GDN `leap_chain_readout` forceinline `gdn_leap.hip`、ELF `tools/elf_note_audit.py` raw_keys 观测）未同步、未重链。

### 7.20.2 top2 集成首轮（远端已结算）

**准入 / 本地落盘**：top2 诊断在本地落盘于 `seams.cpp`（md5 `95be1f2df4d94d95c515efc7cf5ef46b`），环境开关 `HERD_MUSA_B2_TOP2_DIAG` / `HERD_MUSA_B2_TOP2_DIAG_POS` 默认 OFF，五处 `whole_ok` 图门，专用 diag 缓冲。本地契约 `musa_wave_b2_top2_diag_test.py` 结果为 `Ran 15 OK`。

**构建**：远端单文件同步后 md5 对齐；单 ninja 构建 `BUILD_RC=0`，新二进制 md5 `e405c8bdbe106224dd200944942c7761`。

**OFF 对照**：OFF MTP GEN8 `rc=0`，前缀 `[539,1510,35126,74794,2318,63,681,1542]` 逐字一致（与 §7.19.2 warmup16 输出前缀一致）。

**采样原文要点（POS 臂）**：POS30 双臂 GEN64 `rc=0`、P2P 洁净。结果纠偏：本轮 `idx14` 为 MTP `2842` / ND `321`，与 §7.19.6 旧阶梯标签（MTP `321` vs ND `2842`）相反。MTP POS29/30/38 采样行出现 ~3.4e38 巨值且 `top1≠picked`（不可信），POS31 `picked≠top1`；ND POS30 首测 `top1≠picked`、复测自洽，`margin=0.708681107`（`top1=321:16.3211727`，`top2=2842:15.6124916`）；ND POS31 `margin=0.0442419052`（下一位）。

**判定等级（只能写到此）**：成对 margin 未取得，MTP 采样行根因未定，ND 侧首差位非近并列（`0.708681107` 非噪声量级）。不得由此写成 top2 根因已定。采样行修复属单独处理域（采样器缺陷待修），本节不触碰 `seams.cpp`。

**未验证项**：POS295 未测；MTP 采样行巨值根因未定；其余四源文件同步、重链与真机验证均未做。

**watchdog 与 upstream 口径（如实记方法差异）**：watchdog 两轮三项为真；upstream 以抽样 md5 代证 0 脏行——远端无 `.git`，该代证方法与本地 `git status` 口径不同，不得等同表述。

**采样修复本地落盘（远端复测待结算）**：本地 `seams.cpp` md5 `5f68e62e0666f8bc2728e70020dbada2`（top2 采样修复：路线感知门约 `seams.cpp:6017`、lin 后同步约 `seams.cpp:6092-6093`；现场复核锚点函数 `sym_pp_b2_top2_diag_sample`）**仅本地落盘，未同步远端、未重链、未验真机**；远端二进制 `663e631122067c70ae2d8db386cf2145` **不含**该修复，POS30 复测须待其同步后按 §7.21.5 解除条件结算（本节不写复测结果）。

### 7.20.3 基线不变与引用口径（§7.19 原文为准）

- 远端旧基线二进制：`097d6435bb5b3b27bf80dc05fc761bf6`（§7.19.1 谱系不变）。
- 512 首跑（§7.19.3 原文，不变）：MTP 双流 `60.30 / 71.26`，合计 `120.59132466734835`；NoDraft 双流 `45.48 / 48.49`，合计 `90.86764490885368`。性能门与一致性失败判定不变，本节不改写。
- `FULL_MATCH=[(512,512,7),(512,512,29),(512,512,4)]`（§7.19.3 原文不变）。
- ELF Tier-1 目标族与 Tier-2 债务口径以 §7.19.4 原文为准；本节不重述为通过，不写全表清零。

### 7.20.4 其余本地落盘改动（远端未验证项逐条注明）

- **GR R4 融合退役**：文件 `imma_repack.hip`，缺省 `mode=1`。本地对齐状态：`x10c1` / `x15b` / `x10a` 已对齐；`m10v` 尚未核，只能记待核，不得写已对齐。远端未同步、未重链、未验证。
- **QSA 两段式 + `s_args` 停放**：文件 `attention_overhaul.hip`，默认 OFF 不变，SMEM `static_assert<=3072`。本地 MUSA 未编译。远端未同步、未验证。
- **GDN `leap_chain_readout` forceinline 一行**：文件 `gdn_leap.hip`。待远端 ELF 验证（本次本地落盘未附远端 ELF 证据）。
- **ELF raw_keys 观测**：文件 `tools/elf_note_audit.py`，本地 `30 tests OK`。远端 post md5 仍为旧值 `faa6e700c8b080748845254da9b48fc1`（见 §7.19.4），须注明待重同步至远端后与新二进制对账；本次未重同步、未对账。

**§7.21 增补指针（本小节原文保留）**：ELF 第二轮对账表、FUSE_MERGE 短门不一致记录与本地六合同结算见 §7.21.2–§7.21.4；本小节「远端未同步、未重链、未验证」为首轮时点口径，第二集成轮的同步与构建结果只在 §7.21 登记，不回改本小节逐条状态。CF-06 双义消歧：文中 GQA 冷读命题指 §6.4 `CF-06`（推导式 CF-06），硬件三税条目指 §7.12.1 `CF-06/07/08`（观测式 CF-06，双计税 `__shfl_*`），二者不得混引。

### 7.20.5 测试侧状态

本轮本地复跑尾行（单列，不冒充全量 Wave 全绿）：

- `x15b`：`4/4 OK`。
- `l4d`：保留 8 预存红（不洗绿、不改判）。
- `x10a`：`5/5 OK`。
- `n12a`：`Ran 6 OK skipped=1`。
- `m10q3`：`9/9 OK`。
- `m10o`：故意红 3 项保留——`1712>1232`、`1744>1232`、`1872>1360`；不得洗绿。
- `CDM9E` / `X37B` / `X8B2` 本地复跑 OK：仅记为本地复跑结果，与上述本轮尾行分开，不得冒充全量 Wave 全绿。
- `m10v`：待核（尚未核）；本节不写对齐结论。

## 7.21 第二集成轮与本地落盘结算（部分账本）（2026-12-17）

> 本节为**部分账本**：登记第二集成轮已结算证据与本地落盘结算，**未结算项只列缺口与解除条件，不写结论**（§7.21.5）。§7.19 / §7.20 已有数字逐字不变，本节只新增对账与指针。本地落盘项未同步远端、未重链者，一律不得写成已验真机。PASS2 红项仍在的口径贯穿本节：第二轮 ELF 仍有红项（§7.21.2），不得外推为全表红项消除。

### 7.21.1 第二集成轮（远端已结算）

- **二进制谱系**：`e405c8bdbe106224dd200944942c7761` → **`663e631122067c70ae2d8db386cf2145`**（经单文件组同步 + 恰一次 ninja，`BUILD_RC=0`）。
- **同步清单**（5 文件）：`imma_repack.hip`、`imma_repack.hpp`、`attention_overhaul.hip`、`gdn_leap.hip`、`elf_note_audit.py`（`tools/elf_note_audit.py`）。`seams.cpp` 同步前仍为 `95be1f2df4d94d95c515efc7cf5ef46b`，本轮未动（top2 诊断版不变；采样修复 `5f68e62e…` 仅本地，见 §7.21.4）。
- **远端当前二进制**：`build/musa-mp21/upstream/strata-poly` md5 `663e631122067c70ae2d8db386cf2145`。

### 7.21.2 ELF 第二轮对账（逐对象）

- **两遍口径**：PASS1（无 `--audit`）`RC=0`，共 **1157 核**；PASS2（带 `--audit`）`RC=1`（`AUDIT_FAIL` 222，红项在、非提取失败）。
- **逐对象红项计数**（PRIV / SMEM / ATOM）：

| 对象 | 核数 | PRIV | SMEM | ATOM |
|---|---:|---:|---:|---:|
| decode | 822 | 2 | 63 | 5 |
| saw4 | 30 | 1 | 0 | 0 |
| attention_overhaul | 95 | 16 | 21 | 0 |
| qsa_fp16_musa | 23 | 0 | 0 | 0 |
| gdn_leap | 187 | 11 | 53 | 50 |
| **合计** | **1157** | **30** | **137** | **55** |

- **新总数**：`AUDIT_FAIL` 222；合计 PRIV 30 / SMEM 137 / ATOM 55；`cliff 42`；`UNKNOWN 887`；`VGPR>64=375`；`VGPR>48=665`。
- **点名核**：GR `fused_prep_down` 仅剩 4 核 R2（VGPR 75/79、SMEM 2532），4724 B 四核消失；QSA `fuse_merge_window` 43/2080/0/0；Tier-1 EH 五核硬过不变（口径同 §7.19.4）。PASS2 红项仍在（上表逐对象计数非零），不得外推为全表红项消除；`qsa_fp16_musa` 23 核单对象全 0 不代表其余四对象。

### 7.21.3 OFF 短门与 FUSE_MERGE 对照（远端已结算）

- **OFF 短门**：二进制 `663e631122067c70ae2d8db386cf2145` 上 MTP 与 ND 两臂 GEN8 前缀均为 `[539,1510,35126,74794,2318,63,681,1542]`、`rc=0`（与 §7.19.2 / §7.20.2 OFF 前缀一致）。
- **FUSE_MERGE 对照（仅记录）**：可选 `HERD_MUSA_QSA_FUSE_MERGE=1` 短门 tokens 为 `[539,53810,6971,63,20312,57,5042,11]`，与 OFF 自第 2 token 起不一致。仅登记该不一致事实，不写根因；该开关**默认仍 OFF**，不变。

### 7.21.4 本地落盘六合同与 sargs 红项定性（仅本地，未同步远端、未重链、未验真机）

- **采样修复**：`seams.cpp` md5 `5f68e62e0666f8bc2728e70020dbada2`（top2 采样修复：路线感知门约 `seams.cpp:6017`、lin 后同步约 `seams.cpp:6092-6093`；本地现场复核锚点 `sym_pp_b2_top2_diag_sample`）。
- **D1 批 1a**：`imma_u4_experts.hip` md5 `c0bef1ddc710bdce0b861e4aa29be399`（`HerdQRow2v` 约 `:1970/:1971/:2000/:2031-2032`：结构体、static_assert、lambda 返回类型与调用点）。
- **六份新合同测试全绿**（本轮结算口径）：keyunion `Ran 26`；GR fused SMEM `Ran 8`；D1 byval `Ran 12`；sargs park `Ran 8`；QSA twostage PASS（8/8 变异）；GDN chain `Ran 6`。
- **sargs 红项定性**：`GATE_SELECTED_COLD16_NOT_ON` 陈旧红项已定性为**旧测试字节漂移**；现场字节 `evaluate()==[]` 且 sargs 合同 `Ran 8 OK`，源码默认仍 ON（`attention_overhaul.hip:1380`，`ov_musa_qsa_selected_cold16_enabled` 未设/空/`"1"` 均返回 true）。本条只记录定性，不改该开关默认。

### 7.21.5 未结算清单（只列缺口与解除条件，不得写结论）

1. **top2 POS30 复测**（远端在跑，未结算）：须 POS30 六元重复且每行 `picked==top1` 才可信；在此之前 MTP 采样行巨值根因与 §7.20.2 判定等级均不变。解除条件：采样修复 `5f68e62e…` 同步远端并重链后，六元重复采样行全部 `picked==top1` 且 margin 可成对取得，方可由对应域结算改写本条。
2. **DF2 beatloop**（未结算）：`seams.cpp` 中 `musa_sym_pp_bgen_df2_tiktok` 的 `TODO(DF2-DUAL C3)` 仍在（dual-slot draft loop pending，门后 decline）；beatloop 合同现场为 `Ran 10 failures=3`（`musa_wave_df2_beatloop_contract_test.py`）。解除条件：该 TODO 落地为完整双槽 beat 回路且合同全绿、真机双流证据齐备后，由对应域结算；在此之前该入口保持 decline，不得写成双流已接线。
3. **x10c1 测试对齐**（待各自域结算）：解除条件为对齐域给出可复跑的测试结果与字节证据后回填本条。
4. **CDM10A 定性**（待各自域结算）：解除条件为定性域给出判定证据后回填本条；在此之前不写定性结论。
5. **QSA 旧测试分类**（待各自域结算）：解除条件为分类域逐项给出归类与证据后回填本条；sargs 陈旧红项已按 §7.21.4 定性除外，不在此列。

## 7.22 POS30 鉴别、draftvocab512 失败与 ELF Step0 账本（2026-12-17）

> 本节只记已结算证据，禁止外推。§7.19 / §7.20 / §7.21 已有数字逐字不变，本节只新增鉴别结论、失败裁决、Step0 清单与本地合同收割。远端二进制 `1d1c4825634fc78dd0b3492264cda591` 含 sampler 修复 `seams.cpp` `5f68e62e0666f8bc2728e70020dbada2`，不含 D1 `imma_u4_experts.hip` `c0bef1ddc710bdce0b861e4aa29be399`/DF2 拍环。

### 7.22.1 POS30 单变量鉴别（已结算）

逐臂只改单个环境变量，其余口径不变；判定只记「排除为唯一源」或「未定」，不外推根因。

- **`HERD_MUSA_BATCH_MTP=0`**：POS30 仍在，两轮六元组与基线一致；排除为唯一源。
- **`HERD_MUSA_DRAFT_GRAPH=0`**：POS30 仍在，两轮六元组与基线一致；排除为唯一源。
- **ND 对照**：与基线一致（干净），POS30 只在 MTP 臂下复现。
- **`HERD_MUSA_WO_PERHEAD128=0`**：POS30 本身未翻、后缀分叉、ND 干净；未定。**不得写候选、不得写排除**，待后续单变量取证。

### 7.22.2 draftvocab512 失败裁决（已结算）

同一二进制 `1d1c4825634fc78dd0b3492264cda591`，BASE 与 DV32768 双流各 512 计数/511 间隔完整：

|臂|slot0|slot1|slot2|合计|
|---|---:|---:|---:|---:|
|BASE|56.40|66.30|—|112.81|
|DV32768 `--draft-vocab 32768`|56.44|66.59|—|112.88|

- **FULL_MATCH**：slot0 `idx7` BASE `271` vs DV `8242`；slot1、slot2 一致。
- **裁决**：失败。一致性失败覆盖速率微升（合计 112.88 vs 112.81，噪声内），不得写成通过或提速。产物：`/tmp/dv512/`。

### 7.22.3 ELF Step0 清单（仅既有 JSON 提取，非新二进制通过声明）

仅对**五对象既有 JSON** 做 Step0 提取，不重跑审计、不外推到新二进制：

- 总核数 **1157**；红项口径：PRIV **30** / SMEM **137** / ATOM **55** / cliff **42** / UNKNOWN **887**。
- PASS **2** / FAIL **222** 行，为真红（与 §7.21.2 PASS2 `AUDIT_FAIL` 222 同口径）。
- 产物：`/tmp/elf2_lists_step0.json`、`/tmp/elf2_lists_step0.txt`。
- **边界**：本清单**不含 `seams.cpp.o`**（无该对象 JSON 既有提取），**不得称新二进制 ELF 通过**；`1d1c4825…` 的 ELF 对账待其五对象重新提取后另记。

### 7.22.4 本地合同收割（仅本地）

本地复跑尾行（单列，不冒充远端真机或全量 Wave 全绿）：

- `top2` `Ran 17`；`sargs` `Ran 9`；elf `keyunion` `Ran 26`；GR fused SMEM `Ran 8`；`cdm13d` `Ran 6`；`cdm15b` `Ran 8`；`n12a` `Ran 6 skip1`（`skipped=1`）；`m10q3` `Ran 9`；`x10a` `Ran 5`；`x39` `Ran 8`；`cdm9e` `Ran 5`；`x37b` `Ran 4`；`x8b2` `Ran 5`；`sym_cleanup` `Ran 11 skip1`（`skipped=1`）；b2 `rows3` `Ran 10`；`cdm14` `Ran 5`；`tools/verify_modules.py` **21/21**。
- **故意红保留**：`m10o` 仅 3 项 Down SMEM 红——1712>1232、1744>1232、1872>1360；差额最大 `+508` 仍超 4B，**不得拟合上调预算洗绿**。
- `l4d` 保留 8 项预存红，不洗绿、不改判（口径同 §7.20.5）。

### 7.22.5 未决清单（只列缺口，不得写结论）

1. **DF2 拍环**（并行域 `seams.cpp`，本节不记其结果）：若 DF2 拍环域已同时改 `seams.cpp`，本域不记其结果，只在此列「**待集成后补**」；待集成域给出双槽 beat 回路落盘、合同全绿与真机双流证据齐备后，由集成结算补记。在此之前 `musa_sym_pp_bgen_df2_tiktok` 的 `TODO(DF2-DUAL C3)` 双槽 pending 与 §7.21.5 第 2 条门保持不变，不得写成已接线。
2. **POS30 剩余鉴别**：`WO_PERHEAD128` 未定，待后续单变量取证后由对应域结算改写 §7.22.1。
3. **D1 批 1a 远端对账**：`imma_u4_experts.hip` `c0bef1dd…` 本节不含，待与对应域同步与真机证据齐备后另记。

## 7.23 Wave X44 远端构建、ELF 与 512 完整口径账本（2026-12-17）

> 本节只记已结算证据，不改写 §7.19–§7.22 任何数字，不把仅本地落盘或合同绿写成真机通过。远端二进制 **`f6d3716871423fd9a9131b763a3a1ad2`** 含本轮六源文件同步；DF2 双槽拍环仅本地静态合同绿，`--dflash2` 双流真机未验，不得写成已接线交付。ELF PASS2 红项仍在，不得写全表清零。POS30 对照关系未定，diag `picked==top1` 不得写成根因已定。

### 7.23.1 二进制谱系、构建与六文件对账

在本条之前最后列示的远端二进制为 **`1d1c4825634fc78dd0b3492264cda591`**（含 sampler 修复 `seams.cpp` `5f68e62e0666f8bc2728e70020dbada2`；旧谱系原文不变）。本轮由该二进制经六文件同步 + 恰一次 ninja 更新为 **`f6d3716871423fd9a9131b763a3a1ad2`**：`BUILD_RC=0`，155s，6/6 链接；远端 `build/musa-mp21/upstream/strata-poly` 175106040 B，mtime `2026-12-17 17:31:47.572248827 +0800`。

|文件|远端 md5（同步后）|
|---|---|
|`attention_overhaul.hip`|`1c63007b3688a00c1032b08c7b99dfab`|
|`seams_cuda.cpp`|`635c98b7d5dff5fbbe25da246b47c6bd`|
|`imma_repack.hip`|`24801ca33285b1b72c18da5468e4a97a`|
|`seams.cpp`|`362311eca2827851340f3c0e4ae580c3`|
|`imma_u4_experts.hip`|`b8d63ad91b70b2f84419628e77e96e22`|
|`gdn_leap.hip`|`2b29b2be3c6afacf4c99e4babffd9b12`|

watchdog 作业前三项须人工逐字核验并记录在案：`systemctl is-active frp-ssh-watchdog`、`/sys/class/watchdog/watchdog0/state`、`/run/frp-ssh-watchdog.status` 的 `last_probe_ok`；本账本只要求该三项核验口径，不写未见过的回填值。upstream 远端无 `.git`，用 rsync checksum 双向干跑代证 0 脏行，与本地 `git status` 口径不同，不得等同表述。

### 7.23.2 ELF 两遍审计与逐对象对账

PASS1 RC=0 共 1166 核；PASS2 RC=1（真实红项）。逐对象（priv/SMEM/ATOM/cliff/UNKNOWN/>64/>48）：

|对象|核数|priv|SMEM|ATOM|cliff|UNKNOWN|>64|>48|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|decode|833|2|63|5|38|625|190|429|
|gdn_leap|185|9|53|50|4|129|112|138|
|attention_overhaul|95|8|21|0|0|82|56|67|
|qsa_fp16_musa|23|0|0|0|0|22|0|14|
|saw4|30|1|0|0|0|30|7|13|
|**合计**|**1166**|**20**|**137**|**55**|**42**|**888**|**365**|**661**|

与 §7.21.2 第二轮对照：总核 1157→1166，PRIV 30→20，SMEM 137 不变，ATOM 55 不变，cliff 42 不变，UNKNOWN 887→888，>64 375→365，>48 665→661。`qsa_fp16_musa` 单对象 audit failed=false（23 核），不代表其余四对象清零。

点名核：`ov_saw_skinny_fuse_merge_window` vgpr=43 smem=2084 priv=0 atom=0；`imma_u4_c64_perhead128_souter_imma_n8_kernel<2/4/8/16>` vgpr=42/42/42/57 smem=20 priv=0 atom=0，perhead128 全族 n=12 vgpr=42..62 priv=0 atom=0；attention 精确 `ov_saw_skinny_hot` n=9 vgpr=69..110（FuseMode 数值 1 三核 priv=64），精确 `ov_saw_skinny_window_hot` n=9 vgpr=69..105（FuseMode 数值 1 三核 priv=64）；GDN seqs 生产族 n=30 vgpr=107..118 priv=0 atom=0，raw_fp16 n=21 vgpr=77..121 priv=0 atom=0。冷核 skinny 189、window 248、raw mega 89 atom=1、137 atom=1 仍在表。PASS2 红项仍在，不得称 ELF 全绿；Tier-2 债务未清零。

### 7.23.3 512 完整口径：计数完整，一致性与逐槽性能均失败

口径：`split=22`、`--lookup 0`、模型 Swift UD-Q4_K_XL、新二进制。两臂 rc=0，`COMPLETE_COUNTS=[512,512,512]`，间隔 `n=[511,511,511]`。逐槽速率由 timing.json gaps 以 `511000/sum(gaps_ms)` 复算：

|臂|solo|b2slot0|b2slot1|tps2（仅合计）|p95_ms|gap_sums|
|---|---:|---:|---:|---:|---|---|
|MTP|66.445|62.069|73.442|124.13714173704479|[35.938,29.083,26.267]|[7690.5,8232.8,6957.8]|
|ND|54.564|46.249|49.378|92.41439128729142|[18.738,20.416,20.348]|[9365.2,11048.8,10348.8]|

`FULL_MATCH=[(512,512,7),(512,512,29),(512,512,4)]`。solo idx7：MTP 271 vs ND 8242，窗口（`max(0,d-3)` 起）MTP `[550,30784,1622,271,4841,264]`，ND `[550,30784,1622,8242,271,12]`；b2slot0 idx29：MTP 16705 vs ND 43077，窗口 MTP `[56,6457,4337,16705,63,321]`，ND `[56,6457,4337,43077,63,34282]`；b2slot1 idx4：MTP 2081 vs ND 1510，窗口 MTP `[2081,25,264,2081,421,7748]`，ND `[2081,25,264,1510,2852,63]`。

判定分开：一是一致性 **FAIL**（三段均有首差，不得由计数完整或 tps2 合计改判通过）；二是逐槽性能 **FAIL**（双臂双流逐槽全部 <100 tok/s，tps2 仅合计，不得替代逐槽门）。`pos295 smoke` 通过（rc=0、warmup 前缀逐字一致）只证明冒烟跑通。512 收尾双卡 free=14196/16335 MiB，P2P `can01=1 can10=1 enablePeer 0->1=0 1->0=0`，无残留 `strata-poly`/`ninja`；dmesg 基线 WARNING=48、mtgpu 子串=1131、total=3273 → 收尾 WARNING=47、mtgpu=1120、total=3295，`Oops:`/`MMU FAULT`/`MTGPU Card ID`/`reboot fw` 均为 0。计数下降系环形缓冲窗口，只报 delta，不得写 dmesg 全洁净；历史 11:13 find_vma/rwsem 簇不算本轮新增。

### 7.23.4 POS295 diag 三行原文与对照局限

POS295 diag（pos=295=288+7）：MTP row1 `top1=271:21.8563519 top2=321:16.5174332 margin=5.33891869 logit271=21.8563519 logit8242=8.4949789 picked=271`；MTP row0 `top1=8242:19.1185837 top2=271:18.935585 margin=0.182998657 logit271=18.935585 logit8242=19.1185837 picked=8242`；ND row0 `top1=8242:19.3360119 top2=271:19.1332283 margin=0.202783585 logit271=19.1332283 logit8242=19.3360119 picked=8242`。三行均 `picked==top1`，无 ~3.4e38 巨值。

局限（不得外推）：diag 两臂 measured 序列在 idx7 均选 8242，与 512 solo MTP 选 271 不同；行/路径映射未定（MTP window t=2/r2+verify vs ND eval n=1/r1 的确定性路径差仍未定性，近并列与单算子根因均未定）。diag 三行 `picked==top1` 只证明这三行采样行自洽，不得冒充根因已定、不得改判 512 一致性通过。

### 7.23.5 证据文件与保留口径

证据已转存远端 `~/.cache/herd_tmp_bak/x44_512_f6d37168/`，含 operands 两臂 json/timing/err、`run_x44.log`、smoke/diag json 与 err、构建日志与 ELF 两遍 JSON。关键 sha256：operandsmtp.json `30a053e2d20e77cdf1937fed16e789a7f8c08100e3c92f3d88515da66c3431a5`，operandsmtp.timing.json `bda38031070882ff524a54f36cd592aba8c78a7b6bf7dc659904331422c678ab`，operandsnd.json `5510b199009f0459d3454c7b85e3475641766d976bb119436b22015460a349b2`，operandsnd.timing.json `5759ad2abaa47a9dfceccd0c10f0a878104b8c5c7fcbe547a0c8320b76ee31fd`，run_x44.log `3ff2937061dcbd97a39a83da0c68f8d9ccbc35d4a75266cd1d09a5119486d4c5`，pos295_smoke.json `1816cd2c64abe47d3b76575c24d9a7f4f20275dcd7492f6a750ea534aacc966f`，pos295_mtp_x44.json `6aa7d6ef3ccec866097d44fc1e49af9840066ecca63b6b3a5e8a48b18685b265`，pos295_nd_x44.json `a3cfecd47ffcad66b4fe3e5ce39ae10daff6db979684c1be06e3d4c51b0d712c`，x44_build.log `9f89695b4ab59de67336a2d9d8c7081c837905acd339ef0c2f3215a899381b24`，x44_elf_pass1.json `ce608255658f3a6816d3d9a3ae9857fd0d4b1a503389133698cb70b01c4cb29c`，x44_elf_pass2.json `161e4eab3271a2c45809fd33adb59f075ded8334eae87173cca7a6e736dfae6e`；旧证据归档目录 `/tmp/herd512_r4/archive_pre_x44_20261217_173550/`，diag 副本 `/tmp/herd512_r4/operandsmtp_pre_x44.json`。两处目录一律保留，不得删除远端验收证据、旧 operands 归档与该转存目录。

### 7.23.6 未决项（只列缺口，不得写结论）

1. **确定性路径差根因**：MTP 与 ND 在 idx7/29/4 的首差仍未定性；diag 与 512 solo 表象差异（diag 两臂均 8242 vs solo MTP 271）的行/路径映射未定。待单变量逐臂翻二分（如 graphs、GDN conv epilogue、prequant 最小行门、GDN raw FP16/snap、SAW hot tail、`HERD_MUSA_WO_PERHEAD128`），以 solo idx7 是否由 271 翻回 8242 且 ND 保持干净为判据；禁止多变量同改后归因。在此之前不得预写近并列或单算子根因。
2. **DF2 双槽拍环真机**：仅本地静态合同绿，`--dflash2` 双槽真机双流（acc、逐 token 一致、逐槽速率）未验；待证据齐备后另记。在此之前不得写成双流已接线交付，§7.22.5 第 1 条门不变。
3. **双流逐槽性能**：本轮双臂双流逐槽全部 <100 tok/s，距性能门与屋顶线仍远；须基于新二进制 profile 继续难切片优化，不得由 tps2 合计冒充逐槽通过。
4. **ELF 全表债务**：PASS2 红项仍在，attention FuseMode 数值 1 三核 priv=64、SMEM/ATOM/UNKNOWN/cliff 债务未清；不得称 ELF 全绿。

## 7.24 Wave X44 POS295 分支标记鉴别与 row1 物理行终判（2026-12-17）

> 本节只记已结算证据，不改写 §7.19–§7.23 任何数字。远端二进制 **`e8b575ad920fa156005ca2e6e48e524a`** 仅含 tail 分支标记诊断（单文件 `seams.cpp` 同步 + 恰一次 ninja），不作验收交付：完整 512 一致性 FAIL、双流逐槽性能 FAIL 与 ELF PASS2 红项判定仍按 §7.23 不变，本轮未在新二进制重跑完整 512，不得改判通过。row1 物理行已终判，但算子级根因未定，不得写已修或根因已定；`HERD_MUSA_WO_PERHEAD128` 仍未定性。

### 7.24.1 二进制谱系与标记构建

在本条之前最后列示的远端二进制为 **`f6d3716871423fd9a9131b763a3a1ad2`**（§7.23 六文件同步版，旧谱系原文不变）。本轮仅同步 `features/grouped-moe/src/seams.cpp` 一个文件，双边 md5 均为 **`fb96a9c617cb504806847a1e7b0a5f4b`**；`ninja -n` 干跑仅 `[1/2] seams.cpp.o` 与 `[2/2] Linking` 两步、无 `iq_kernels.cu.o`；恰一次 ninja `BUILD_RC=0`，40s，2 步完成。远端 `build/musa-mp21/upstream/strata-poly` md5 **`e8b575ad920fa156005ca2e6e48e524a`**，175105592 B。构建日志 `/tmp/x44_branch_build.log`（两行：编译 `seams.cpp.o` + 链接）。watchdog 作业前三项核验口径同 §7.23.1；upstream 远端无 `.git`，用 rsync checksum 双向干跑代证 0 脏行，与本地 `git status` 口径不同，不得等同表述。本地双合同复跑：旧 `musa_wave_b2_top2_diag_test.py` Ran 17 OK，新 `musa_wave_b2_top2_diag_branch_test.py` Ran 9 OK（含三变异体杀伤）。

### 7.24.2 旧矩阵五臂逐臂表（二进制 f6d37168，diag 无标记）

口径：doc288 prompt、`split=22`、`--kv q8_0`、`--max-context 4096`、`--batch 8`、`--lookup 0`、measured GEN16；`pos=288+7=295`。五臂 rc=0、warmup_match=true、md5_ok=true。a4（`HERD_MUSA_WO_PERHEAD128=0`）、a5（`HERD_MUSA_DRAFT_GRAPH=0`）缺失未收集（仅 `a4.err` 载模残片，无 json），不得补写。

|臂|单变量|tokens[7]|与 a0mtp 逐字相同|diag 行数|
|---|---|---:|---|---:|
|a0nd|diag OFF，`--no-draft`|8242|否|0|
|a0mtp|diag OFF，`--batch-mtp`|271|基线|0|
|a1|DIAG=1 POS=295|8242|否|2|
|a2|a1 + `HERD_MUSA_LMHEAD_FUSED_ARGMAX=0`|271|是|2|
|a3|a1 + `HERD_MUSA_BATCH_MTP=0`|8242|否|2|

a1/a3 的 diag 两行逐字相同：row1 `top1=271:21.8563519 top2=321:16.5174332 margin=5.33891869 logit271=21.8563519 logit8242=8.4949789 picked=271`；row0 `top1=8242:19.1185837 top2=271:18.935585 margin=0.182998657 logit271=18.935585 logit8242=19.1185837 picked=8242`。a2 两行：row1 `top1=271:22.1649857 top2=321:16.6284485 margin=5.53653717 logit271=22.1649857 logit8242=7.64420033 picked=0`；row0 `top1=271:19.2649097 top2=8242:19.135664 margin=0.129245758 logit271=19.2649097 logit8242=19.135664 picked=0`（`picked=0` 系 nopicks 路径 host_picks 未填，以 top1 与 tokens 为准）。a2 tokens 与 a0mtp 逐字相同：`[35541,424,13,271,550,30784,1622,271,4841,264,8313,494,264,8602,6725,1510]`。五臂收尾 P2P 双卡 free=14196/16335 MiB、`admit_after=true`；dmesg 只报 delta：WARNING 47→47→47→47→48→47（arm 间环形缓冲口径），`Oops:`/`MMU FAULT`/`MTGPU Card ID`/`reboot fw` 均为 0，不得写 dmesg 全洁净。

### 7.24.3 带标记三臂 diag 行原文表（二进制 e8b575ad，smoke 通过）

smoke（diag OFF）：rc=0、warmup 前缀 `[539,1510,35126,74794,2318,63,681,1542]` 逐字一致（warm_match=true）、diag 0 行，只证明冒烟跑通。

ma1（DIAG=1 POS=295）：tokens[7]=8242，最终 tokens `[35541,424,13,271,550,30784,1622,8242,271,12,2972,3833,8313,11,799,3377]`。diag 两行原文：

- `[herd-top2diag] arm=mtp pos=295 row=1 top1=271:21.8563519 top2=321:16.5174332 margin=5.33891869 logit271=21.8563519 logit8242=8.4949789 picked=271 branch=split_fused mode=2 base=293 n=3 picks=1 evaldst=0 off=0 split=1 dev=1 draft=1`
- `[herd-top2diag] arm=mtp pos=295 row=0 top1=8242:19.1185837 top2=271:18.935585 margin=0.182998657 logit271=18.935585 logit8242=19.1185837 picked=8242 branch=split_fused mode=1 base=-1 n=1 picks=1 evaldst=1 off=0 split=1 dev=1 draft=1`

ma2（ma1 + `HERD_MUSA_LMHEAD_FUSED_ARGMAX=0`）：tokens[7]=271，最终 tokens 与 a0mtp 逐字相同。diag 两行原文：

- `[herd-top2diag] arm=mtp pos=295 row=1 top1=271:22.1649857 top2=321:16.6284485 margin=5.53653717 logit271=22.1649857 logit8242=7.64420033 picked=0 branch=nopicks_lin mode=2 base=293 n=2 picks=0 evaldst=0 off=0 split=0 dev=1 draft=1`
- `[herd-top2diag] arm=mtp pos=295 row=0 top1=271:19.2649097 top2=8242:19.135664 margin=0.129245758 logit271=19.2649097 logit8242=19.135664 picked=0 branch=nopicks_lin mode=1 base=-1 n=1 picks=0 evaldst=1 off=0 split=0 dev=1 draft=1`

ma3（ma1 + `HERD_MUSA_BATCH_MTP=0`）：tokens[7]=8242，diag 两行与 ma1 逐行相同（含 `branch=split_fused mode=2 base=293 n=3` 与 `mode=1 base=-1 n=1 evaldst=1`）。

### 7.24.4 row1 物理行终判（只写到证据支持的结论）

row1 是 window 尾调用的 i=1 物理行（`branch=split_fused, mode=2, base_pos=293, n=3, evaldst=0`，`row_pos=293+1+1=295`）预测 idx7 得 271；紧随其后的 row0 是单行 eval 尾调用的 i=0 物理行（`branch=split_fused, mode=1, base=-1, n=1, evaldst=1`）重预测同一 idx7 得 8242。diag 开启时最终提交采用 row0/eval 行（ma1/ma3 tokens[7]=8242）；diag 关闭的生产提交为 271，与 window 行预测一致。两行 logits 实质不同（271: 21.856 vs 18.936；8242: 8.495 vs 19.119），非舍入或近并列翻转。ma2 关 `HERD_MUSA_LMHEAD_FUSED_ARGMAX=0` 后两行改走 `nopicks_lin` 同选 271 且 tokens[7]=271，证明 window 与 eval 的分叉仅在 split_fused 路径出现；ma3 关 `HERD_MUSA_BATCH_MTP=0` 与 ma1 逐行相同，`BATCH_MTP` 不是该分叉的翻转开关。根因由此收窄至 split lm_head fused 路径下 window 的 `xn_` 行与 eval 的 `xn_` 行不一致（输入行/状态来源），算子级根因未定，不得写已修或根因已定；`HERD_MUSA_WO_PERHEAD128`（旧 a4 缺臂）仍未定性。512 一致性 FAIL、双流逐槽性能 FAIL 与 ELF PASS2 红项判定仍按 §7.23 不变，本轮未在新二进制重跑完整 512，不得改判通过。

### 7.24.5 证据文件与保留口径

旧矩阵证据：远端 `/tmp/x44_diagmatrix/`（a0nd/a0mtp/a1/a2/a3 的 json+err、`matrix_run.log`、`run_diagmatrix.py`）。带标记证据：远端 `/tmp/x44_branchmark/`（smoke/ma1/ma2/ma3 的 json+err、`branchmark_run.log`、`run_branchmark.py`）与构建日志 `/tmp/x44_branch_build.log`。两处目录及既有 `/tmp/herd512_r4/`、转存目录 `~/.cache/herd_tmp_bak/x44_512_f6d37168/` 一律保留，不得删除远端验收证据。收尾：两次收尾复核均无残留 `strata-poly`/`ninja` 进程，P2P 双卡 free=14196/16335 MiB、`admit_after=true`，watchdog `active`/`active`/`last_probe_ok=true`；dmesg 只报计数 delta（带标记四臂 WARNING 48→48→47→48→48，`Oops:`/`MMU FAULT`/`MTGPU Card ID`/`reboot fw` 均为 0），不得写 dmesg 全洁净。

### 7.24.6 未决项（只列缺口，不得写结论）

1. **算子级根因待定位**：已收窄至 split lm_head fused 路径下 window/eval 两条 `xn_` 行的输入行或状态来源不一致；须按最小单变量继续定位（window 行 `xn_` 与 eval 行 `xn_` 的来源/步长/scratch 复用），禁止多变量同改后归因。在此之前不得预写单算子根因或已修复。
2. **WO_PERHEAD128 未定性**：旧矩阵 a4 缺臂，本节不补跑；`HERD_MUSA_WO_PERHEAD128=0` 与本分叉的关系仍未定，须后续单变量取证后由对应域结算。
3. **新二进制完整 512 未重跑**：`e8b575ad…` 仅完成 diag 标记三臂与 smoke；完整 512 一致性、逐槽性能与 ELF 两遍审计均未在新二进制重跑，§7.23 判定不变，不得外推改判。
4. **DF2 双槽拍环真机**：仍仅本地静态合同绿，`--dflash2` 双槽真机双流未验；在此之前不得写成双流已接线交付，§7.22.5 第 1 条门不变。

## 7.25 Wave X44 六臂矩阵与 xn checksum 终判 H-a（2026-12-17）

> 本节只记已结算证据，不改写 §7.19–§7.24 任何数字。远端二进制 **`02bbbf1f16640747be648c36a23936c1`** 仅含 diag-only `xn_` checksum 诊断（单文件 `seams.cpp` 同步 + 恰一次 ninja），不作验收交付：完整 512 一致性 FAIL、双流逐槽性能 FAIL 与 ELF PASS2 红项判定仍按 §7.23 不变，本轮未在新二进制重跑完整 512 与 ELF 两遍审计，不得改判通过。**H-a 已终判成立**，但算子级根因仍未定，不得写已修或单算子根因已定。

### 7.25.1 二进制谱系与 checksum 构建对账

在本条之前最后列示的远端二进制为 **`e8b575ad920fa156005ca2e6e48e524a`**（§7.24 分支标记版，旧谱系原文不变）。本轮本地在 `features/grouped-moe/src/seams.cpp` 的 `sym_pp_b2_top2_diag_sample` 增补 diag-only `xn_` checksum（false 分支首次流同步后、单行 `lin` 前同步拷回 `xn_row` 并在日志行尾追加 `xn_sum/xn_absmax/xn_first/xn_ok`，true 分支保持 `xn_ok=0`），新增合同 `features/grouped-moe/tests/musa_wave_x44_diag_xn_checksum_test.py`；本地三合同复跑全绿：旧 `musa_wave_b2_top2_diag_test.py` Ran 17 OK、`musa_wave_b2_top2_diag_branch_test.py` Ran 9 OK、新 `musa_wave_x44_diag_xn_checksum_test.py` Ran 9 OK（含三变异体杀伤）。

远端集成仅同步 `features/grouped-moe/src/seams.cpp` 单文件，双边 md5 均为 **`0816c9511a2a7a31f99b3f14e20b4b39`**；`ninja -n` 干跑仅 `[1/2] seams.cpp.o` 与 `[2/2] Linking` 两步、无 `iq_kernels.cu.o`；恰一次 ninja `BUILD_RC=0`，40s，2 步完成。远端 `build/musa-mp21/upstream/strata-poly` md5 **`02bbbf1f16640747be648c36a23936c1`**，175106296 B，mtime `2026-12-17 18:10:48.428827508 +0800`，构建日志 `/tmp/x44_xn_build.log`。watchdog 作业前三项核验口径同 §7.23.1（收尾核验 `active`/`active`/`last_probe_ok=true`，`2026-12-17 18:16:39`）；upstream 本地 `git status` 为 0 脏行，远端无 `.git` 以 rsync checksum 双向干跑代证，方法口径不同，不得等同表述。

### 7.25.2 `e8b575ad` 六臂矩阵逐臂表（`/tmp/x44_splitdiag/`）

口径：doc288 prompt、`split=22`、`--kv q8_0`、`--max-context 4096`、`--batch 8`、`--lookup 0`、measured GEN16；`pos=288+7=295`；脚本 `/tmp/x44_splitdiag/run_splitdiag.py`（md5 `7cb6a53854d2d95261b647551709f126`）。六臂全部 `rc=0`、`md5_ok=true`、`warmup_match=true`、`admit_after=true`、`p2p={0:[14196,16335],1:[14196,16335]}`。

|臂|单变量|tokens[7]|diag 行（row / branch / mode / n）|关键 logits / margin|eq_ma1|rc|
|---|---|---:|---|---|---|---:|
|s0mtpoff|diag OFF，`--batch-mtp`|271|0 行|—|否|0|
|s1ndon|`--no-draft`，DIAG=1 POS=295|8242|row0 / `split_fused` / mode=1 / n=1|`8242:19.3360119` vs `271:19.1332283`，margin `0.202783585`|是|0|
|s2ndon_nofused|s1 + `HERD_MUSA_LMHEAD_FUSED_ARGMAX=0`|8242|row0 / `picks_lin` / mode=1 / n=1|`8242:19.3360119` vs `271:19.1332283`，margin `0.202783585`（与 s1 逐字一致）|是|0|
|s3mtpon_wo0|`--batch-mtp` DIAG=1 + `HERD_MUSA_WO_PERHEAD128=0`|8242|row1 `split_fused` m=2 n=3；row0 `split_fused` m=1 n=1|row1 `271:21.8658676` (`8242:8.0779686`, m `5.31526947`)；row0 `8242:19.3106556` vs `271:18.8173485` (m `0.493307114`)|是|0|
|s4mtpon_dg0|`--batch-mtp` DIAG=1 + `HERD_MUSA_DRAFT_GRAPH=0`|8242|row1 `split_fused` m=2 n=3；row0 `split_fused` m=1 n=1|与 ma1 逐行一致（row1 `271:21.8563519` m `5.33891869`；row0 `8242:19.1185837` vs `271:18.935585` m `0.182998657`）|是|0|
|s5mtpon_nograph|`--batch-mtp` DIAG=1 + `--no-graphs`|8242|row1 `split_fused` m=2 n=3；row0 `split_fused` m=1 n=1|row1 `271:21.8289394` (`8242:7.78574657`, m `5.36140633`)；row0 `8242:19.0707951` vs `271:18.9111214` (m `0.159673691`)|是|0|

鉴别结论：`HERD_MUSA_WO_PERHEAD128=0`（s3，同时在 DIAG=1 POS=295 口径补齐 §7.24.6 第 2 条缺臂，不改写 §7.24 原文）、`HERD_MUSA_DRAFT_GRAPH=0`（s4）与 `--no-graphs`（s5）均不翻转 `tokens[7]`（仍 8242）且两行 `branch/mode/n` 保持不变，排除为唯一翻转源。ND 侧 s1 与 s2 数值逐字相同，说明 ND 单行在 `split_fused` 重算与 `picks_lin` 直读间一致；而 s1 ND eval 行（`19.3360119`/`19.1332283`）与 ma1 MTP eval 行（`19.1185837`/`18.935585`）差约 0.2 logit，指向进入 tail 前的 `xn_` 状态已不同。

### 7.25.3 `02bbbf1f` smoke、X1/X2 原文与 `xn_` checksum 逐值比对（`/tmp/x44_xnmark/`）

脚本 `/tmp/x44_xnmark/run_xnmark.py`（md5 `50dd3106e676506342738fa6fc496177`）。三臂全部 `rc=0`、`md5_ok=true`、`warmup_match=true`、`admit_after=true`、`p2p={0:[14196,16335],1:[14196,16335]}`：

- **smoke（diag OFF）**：`rc=0`，warmup 前缀 `[539,1510,35126,74794,2318,63,681,1542]` 逐字一致，diag 0 行（只证明冒烟跑通）。
- **X1（`--batch-mtp` DIAG=1 POS=295）**：`tokens[7]=8242`（与 ma1 逐字相同），diag 两行原文：
  - `[herd-top2diag] arm=mtp pos=295 row=1 top1=271:21.8563519 top2=321:16.5174332 margin=5.33891869 logit271=21.8563519 logit8242=8.4949789 picked=271 branch=split_fused mode=2 base=293 n=3 picks=1 evaldst=0 off=0 split=1 dev=1 draft=1 xn_sum=268.662009 xn_absmax=25.5842896 xn_first=2.20311236 xn_ok=1`
  - `[herd-top2diag] arm=mtp pos=295 row=0 top1=8242:19.1185837 top2=271:18.935585 margin=0.182998657 logit271=18.935585 logit8242=19.1185837 picked=8242 branch=split_fused mode=1 base=-1 n=1 picks=1 evaldst=1 off=0 split=1 dev=1 draft=1 xn_sum=176.158546 xn_absmax=38.1871376 xn_first=-1.02806902 xn_ok=1`
- **X2（`--no-draft` DIAG=1 POS=295）**：`tokens[7]=8242`（与 ma1 逐字相同），diag 一行原文：
  - `[herd-top2diag] arm=nd pos=295 row=0 top1=8242:19.3360119 top2=271:19.1332283 margin=0.202783585 logit271=19.1332283 logit8242=19.3360119 picked=8242 branch=split_fused mode=1 base=-1 n=1 picks=1 evaldst=1 off=0 split=1 dev=1 draft=0 xn_sum=169.256321 xn_absmax=38.2991791 xn_first=-1.12102413 xn_ok=1`

`xn_` checksum 四字段逐值比对表：

|采样行|branch / mode / n|top1 / margin|`xn_sum`|`xn_absmax`|`xn_first`|`xn_ok`|
|---|---|---|---:|---:|---:|---:|
|X1 window (row1)|`split_fused` / mode=2 / n=3|271 / 5.33891869|`268.662009`|`25.5842896`|`2.20311236`|1|
|X1 eval (row0)|`split_fused` / mode=1 / n=1|8242 / 0.182998657|`176.158546`|`38.1871376`|`-1.02806902`|1|
|X2 ND (row0)|`split_fused` / mode=1 / n=1|8242 / 0.202783585|`169.256321`|`38.2991791`|`-1.12102413`|1|

### 7.25.4 H-a 终判与结论边界

- **H-a 成立（已终判）**：X1 中 window 行与 eval 行的 `xn_sum`/`xn_absmax`/`xn_first` 三字段逐值显著不同（`268.662009`/`25.5842896`/`2.20311236` vs `176.158546`/`38.1871376`/`-1.02806902`，`xn_ok` 均为 1），证明进入 tail 与 diag 单行 `lin` 之前，`xn_` 输入行本身已分叉。
- **MTP-eval 与 ND-eval 亦分叉**：X1 eval 行与 X2 ND 行的三字段同样不同（`176.158546`/`38.1871376`/`-1.02806902` vs `169.256321`/`38.2991791`/`-1.12102413`），证明 MTP `window → keep` 回滚后的 eval 状态与纯 ND 状态并不一致。
- **边界（不得外推）**：算子级根因（具体由 GDN/conv4/snap/hot_tail/window 多行输入或 keep 回滚哪一环引入）仍未定，不得写已修或单算子根因已定；完整 512 一致性 FAIL、双流逐槽性能 FAIL 与 ELF PASS2 红项判定均按 §7.23 不变，不得改判通过。

### 7.25.5 证据保留口径与收尾状态

- **保留目录**：远端 `/tmp/x44_splitdiag/`（`s0mtpoff`/`s1ndon`/`s2ndon_nofused`/`s3mtpon_wo0`/`s4mtpon_dg0`/`s5mtpon_nograph` 的 json+err、`splitdiag_run.log`、`run_splitdiag.py`）、`/tmp/x44_xnmark/`（`smoke`/`x1`/`x2` 的 json+err、`xnmark_run.log`、`run_xnmark.py`）与构建日志 `/tmp/x44_xn_build.log`，连同既有 `/tmp/x44_diagmatrix/`、`/tmp/x44_branchmark/`、`/tmp/herd512_r4/`、转存目录 `~/.cache/herd_tmp_bak/x44_512_f6d37168/` 一律保留，不得删除远端验收证据。
- **收尾核验**：无残留 `strata-poly`/`ninja` 进程；双卡 P2P `free=14196/16335 MiB`、`admit_after=true`；watchdog `active`/`active`/`last_probe_ok=true`。
- **dmesg delta（只报计数差，不得写全洁净）**：两轮全部九臂 `Oops:`/`MMU FAULT`/`MTGPU Card ID`/`reboot fw` 均为 0；六臂矩阵 `WARNING` 环形计数 `48→47→47→47→48→48→49`（`mtgpu` `1125→1131→1138→1151→1128→1129→1140`），checksum 三臂 `WARNING` `49→48→48→47`（`mtgpu` `1140→1119→1138→1125`）。

### 7.25.6 未决项（只列缺口，不得写结论）

1. **window→keep→eval 算子级状态分叉根因待定**：H-a 已证实 `xn_` 在进入 tail/lin 之前已分叉，须继续按源码与单变量定位 `window(n=2/3) → keep → eval(n=1)` 中 GDN/conv4/snap/QSA hot_tail 哪一环造成状态偏移；在此之前不得预写单算子根因或已修复。
2. **新二进制完整 512 与 ELF 两遍审计未重跑**：`02bbbf1f…` 仅完成 smoke 与 X1/X2 diag 复跑；完整 512 一致性、逐槽性能与 ELF 两遍审计均未重跑，§7.23 判定不变，不得外推改判。
3. **双流逐槽性能门未过**：§7.23 完整 512 双流逐槽全部 <100 tok/s，ELF PASS2 红项仍在，距屋顶线与性能门仍远。
4. **DF2 双槽拍环真机未验**：仍仅本地静态合同绿，`--dflash2` 双槽真机双流未验；在此之前不得写成双流已接线交付，§7.22.5 第 1 条门不变。

## 7.26 Wave X44 kDirectSplit1 去 priv=64 构建、ELF 复验与短门 smoke 账本（2026-12-17）

> 本节只记已结算证据，不改写 §7.19–§7.25 任何数字。远端二进制 **`2fb44a2561bb306619a20c118a1f8323`** 仅含 `attention_overhaul.hip` 中 `kDirectSplit1` MUSA 尾声 Option A 去 `priv=64` 修复与短门 smoke 验证，不作完整 512 验收交付：完整 512 一致性 FAIL、双流逐槽性能 FAIL 与 ELF PASS2 红项判定仍按 §7.23 不变，本轮未在新二进制重跑完整 512，不得改判通过。ELF PASS2 仍为 `RC=1`（`AUDIT_FAIL=206`），不得称 ELF 全绿。

### 7.26.1 二进制谱系、单文件同步与构建对账

在本条之前最后列示的远端二进制为 **`02bbbf1f16640747be648c36a23936c1`**（§7.25 `xn_` checksum 诊断版，旧谱系原文不变）。本轮本地仅修改 `features/turboquant-kv/src/attention_overhaul.hip:3166-3185`（`ov_saw_regq_hottail_scan` 内 `kDirectSplit1` MUSA 尾声块 Option A：保留外层 `#pragma unroll 1` 与 `for (int hh = 0; hh < 8; ++hh)`，以 8 路常量下标 `switch (hh)` 标量化读取 `acc[0..7][0..1]` 消除 64 B 栈溢出；双核函数体无改动 `NO_DUAL_BODY_DIFF`，128T 裸参 `query/scale` 与独立 `s_shrink` 均未触碰）。

本地门禁（最后一次编辑后实跑，分列通过与既有历史红，未改旧测试洗绿）：
- **通过（8 项）**：新合同 `musa_wave_x44_qsa_directsplit1_priv0_test.py` `Ran 8 OK`（M1–M4 变异体全杀与负控）、`musa_wave_x44_qsa_sargs_unpark_test.py` `Ran 3 OK`、`musa_wave_qsa_sargs_park_query_test.py` `Ran 8 OK`、`musa_wave_x44_qsa_fuse_shrink_isolation_test.py` `Ran 3 OK`、`musa_wave_qsa_fuse_merge_twostage_test.py` `PASS live green, mutants killed 8/8`、`musa_wave_x2_qsa_zero_shfl_ballot_test.py` `Ran 4 OK`、`musa_wave_cdm13d_sparse_cold16_test.py` `Ran 6 OK`、`tools/verify_modules.py --build-dir build/cuda-sm86` `21/21 checks passed`。
- **既有历史红（4 项，非本切片引入、未洗绿）**：`musa_wave_cdm9f_qsa128_vgpr64_test.py`（`Ran 5 FAILED failures=6`）、`musa_wave_m4a_qsa_split1_zero_atomic_test.py`（`RED 1/4 passing`）、`musa_wave_m8b1_qsa_smem3k_cliff_test.py`（`Ran 8 FAILED failures=2`）、`musa_wave_m10q2_saw4_16splits_vec_lds_test.py`（`Ran 11 FAILED failures=3, errors=1`）。

远端集成仅同步 `features/turboquant-kv/src/attention_overhaul.hip` 单文件（远端旧 md5 `1c63007b3688a00c1032b08c7b99dfab` → 双边一致 **`6bc85ac6c74879f79d2fbb232bbe6696`**）；`ninja -C build/musa-mp21 -n strata-poly` 干跑仅 `[1/2] attention_overhaul.hip.o` 与 `[2/2] Linking` 两步、`0` `iq_kernels`；恰一次 ninja `BUILD_RC=0`，28s，2 步完成。新二进制 `build/musa-mp21/upstream/strata-poly` md5 **`2fb44a2561bb306619a20c118a1f8323`**，175094008 B，mtime `2026-12-17 18:28:08.737834260 +0800`，构建日志 `/tmp/x44_split1priv_build.log`。watchdog 作业前三项核验口径同 §7.23.1（复核时点 `active`/`active`/`last_probe_ok=true`，`2026-12-17 18:33:50`）；upstream 本地 `git status` 为 0 脏行，远端无 `.git` 以 rsync checksum 双向干跑代证，方法口径不同，不得等同表述。

### 7.26.2 五对象 ELF 两遍审计与 vs §7.23.2 delta 表

PASS1 `RC=0`（`/tmp/x44_split1priv_elf_pass1.json`），PASS2 `RC=1`（`/tmp/x44_split1priv_elf_pass2.json`，日志 `/tmp/x44_split1priv_elf_pass2.log`；`AUDIT_FAIL` 由 212 降至 **206**，分类：`SMEM_OVER_3072=137`、`ATOM_NONZERO=55`、`PRIV_NONZERO=14`）。

|对象|核数|PRIV|SMEM|ATOM|cliff|UNKNOWN|>64|>48|audit_failed|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|`decode`|833|2|63|5|38|625|190|429|`True`|
|`gdn_leap`|185|9|53|50|4|129|112|138|`True`|
|`attention_overhaul`|95|**2**|21|0|0|82|56|67|`True`|
|`qsa_fp16_musa`|23|0|0|0|0|22|0|14|`False`|
|`saw4`|30|1|0|0|0|30|7|13|`True`|
|**合计**|**1166**|**14**|**137**|**55**|**42**|**888**|**365**|**661**|`PASS2 RC=1`|
|**delta vs §7.23.2**|0|**-6**|0|0|0|0|0|0|`AUDIT_FAIL -6 (212→206)`|

口径边界：`qsa_fp16_musa` 单对象 23 核 `failed=False` 不外推全表；PASS2 仍有 206 项红项（PRIV 14 / SMEM 137 / ATOM 55）与 cliff 42 / UNKNOWN 888，不得称 ELF 全绿或全表清零。

### 7.26.3 6 枚 `kDirectSplit1` 核对比与 `attention_overhaul.hip.o` 剩余 `PRIV!=0` 核

6 枚 `kDirectSplit1`（`QsaFuseModeE1`）核实测全部实现 `priv 64→0` 且 VGPR 各降 31（SMEM/ATOM 不变）：

|核精确全名|旧 (VGPR/SMEM/PRIV/ATOM)|新 (VGPR/SMEM/PRIV/ATOM)|
|---|---|---|
|`_ZN4herd6turbo312_GLOBAL__N_124ov_saw_skinny_window_hotILNS1_11QsaFuseModeE1ELb1ELb0EEEvPKfPKhPKtS7_S9_S9_S9_PfiilPKxiiibfiiSA_Pj`|100 / 11136 / 64 / 0|**69** / 11136 / **0** / 0|
|`_ZN4herd6turbo312_GLOBAL__N_124ov_saw_skinny_window_hotILNS1_11QsaFuseModeE1ELb0ELb1EEEvPKfPKhPKtS7_S9_S9_S9_PfiilPKxiiibfiiSA_Pj`|101 / 2944 / 64 / 0|**70** / 2944 / **0** / 0|
|`_ZN4herd6turbo312_GLOBAL__N_124ov_saw_skinny_window_hotILNS1_11QsaFuseModeE1ELb0ELb0EEEvPKfPKhPKtS7_S9_S9_S9_PfiilPKxiiibfiiSA_Pj`|105 / 2944 / 64 / 0|**74** / 2944 / **0** / 0|
|`_ZN4herd6turbo312_GLOBAL__N_117ov_saw_skinny_hotILNS1_11QsaFuseModeE1ELb1ELb0EEEvPKfPKhPKtS7_S9_S9_S9_PfilPKxiifiiSA_Pj`|100 / 11136 / 64 / 0|**69** / 11136 / **0** / 0|
|`_ZN4herd6turbo312_GLOBAL__N_117ov_saw_skinny_hotILNS1_11QsaFuseModeE1ELb0ELb1EEEvPKfPKhPKtS7_S9_S9_S9_PfilPKxiifiiSA_Pj`|101 / 2944 / 64 / 0|**70** / 2944 / **0** / 0|
|`_ZN4herd6turbo312_GLOBAL__N_117ov_saw_skinny_hotILNS1_11QsaFuseModeE1ELb0ELb0EEEvPKfPKhPKtS7_S9_S9_S9_PfilPKxiifiiSA_Pj`|110 / 2944 / 64 / 0|**79** / 2944 / **0** / 0|

`attention_overhaul.hip.o` 剩余 2 枚 `PRIV!=0` 核精确全名（实证非双核；全部 6 枚 `256t_dual` 实例均为 `priv=0, atom=0, vgpr=61..62, smem=2784..2864`）：

|核精确全名|VGPR|SMEM|PRIV|ATOM|
|---|---:|---:|---:|---:|
|`_ZN4herd6turbo319saw4_prefill_detail31gemm_saw4_keys_imma_musa_kernelENS1_8ArgsSaw4E`|124|11284|64|0|
|`_ZN4herd6turbo312_GLOBAL__N_113ov_score_fastEPKfPKaPKtPfiilPKxiiibfii`|73|532|256|0|

### 7.26.4 短门 smoke 与判定边界

- **smoke（`/tmp/x44_split1priv_smoke/smoke.json`，diag OFF）**：参数 `--layer-split 22 --kv q8_0 --max-context 4096 --batch 8 --batch-mtp --lookup 0`，warmup16 GEN8（`bound<=64` 直接覆盖默认可达的 `kDirectSplit1` 路径）。实测：`md5=2fb44a2561bb306619a20c118a1f8323`、`md5_ok=true`、`rc=0`、`warmup_tokens=[539,1510,35126,74794,2318,63,681,1542]`、`warmup_match=true`、`wall_s=44.7`、`DONE 8 16 622.3 116.7 length 3 3 0 7360 7360 0 0 0.0 16 0`。
- **判定边界**：本短门仅证明 warmup16 GEN8 冒烟通过，未在新二进制重跑完整 512；§7.23 完整 512 一致性 FAIL 与双流逐槽性能 FAIL 判定均不变，不得改判通过。

### 7.26.5 证据目录保留口径与收尾状态

- **保留目录与产物**：远端 `/tmp/x44_split1priv_build.log`、`/tmp/x44_split1priv_elf_pass1.json`、`/tmp/x44_split1priv_elf_pass2.json`、`/tmp/x44_split1priv_elf_pass2.log`、`/tmp/x44_split1priv_smoke/`（`smoke.json`/`smoke.err`/`smoke_run.log`/`run_smoke.py`），连同既有 `/tmp/x44_splitdiag/`、`/tmp/x44_xnmark/`、`/tmp/x44_xn_build.log`、`/tmp/x44_diagmatrix/`、`/tmp/x44_branchmark/`、`/tmp/herd512_r4/`、转存目录 `~/.cache/herd_tmp_bak/x44_512_f6d37168/` 一律保留，不得删除远端验收证据。
- **收尾核验**：无残留 `strata-poly`/`ninja` 进程；双卡 P2P `free=14196/16335 MiB`、`admit_after=true`；watchdog `active`/`active`/`last_probe_ok=true`。
- **dmesg delta（只报计数差，不得写全洁净）**：smoke 前后 `WARNING` `47→48`、`mtgpu` `1125→1133`，`Oops:`/`MMU FAULT`/`MTGPU Card ID`/`reboot fw` 均为 `0`。

### 7.26.6 未决项（只列缺口，不得写结论）

1. **window→keep→eval 算子级状态分叉根因待定**：§7.25 已终判 H-a 成立，仍须从源码与单变量定位 `window(n=2/3) → keep → eval(n=1)` 中 GDN/conv4/snap/QSA hot_tail 造成 `xn_` 偏移的算子级根因；在此之前不得预写单算子根因或已修复。
2. **新二进制完整 512 未重跑**：`2fb44a25…` 仅完成 ELF 两遍复验与 warmup16 短门 smoke；完整 512 一致性与逐槽性能均未重跑，§7.23 判定不变，不得外推改判。
3. **双流逐槽性能门未过**：§7.23 完整 512 双流逐槽全部 <100 tok/s，距屋顶线与性能门仍远。
4. **ELF PASS2 剩余 206 项债务未清**：全表仍余 PRIV 14 / SMEM 137 / ATOM 55、cliff 42 / UNKNOWN 888，不得称 ELF 全绿。
5. **DF2 双槽拍环真机未验**：仍仅本地静态合同绿，`--dflash2` 双槽真机双流未验；在此之前不得写成双流已接线交付，§7.22.5 第 1 条门不变。

## 7.27 Wave X44 收工交接（2026-12-17）

本次只核对本地源码与已有账本，未重新构建、连接测试机或跑 GPU。六份本地源码的 MD5 与各自最后一次同步记录相符：§7.23.1 的六文件中，`features/grouped-moe/src/seams.cpp` 以 §7.25.1 为准，`attention_overhaul.hip` 以 §7.26.1 为准，其余四份沿用 §7.23.1。不是对远端现状的重新核验。

|要回答的问题|应引用的证据|不能推出的结论|
|---|---|---|
|双流每槽达到 100 tok/s 了吗？|§7.23.3 `f6d37168…`：MTP 两槽 62.07 / 73.44 tok/s，合计 124.14；单流和两槽各 512 token、511 间隔。MTP 与 NoDraft 的零基首差依次为 7 / 29 / 4。|合计不能代替逐槽；计数完整不能代替一致性。|
|首差从哪里开始？|§7.24–§7.25：doc288 的 **单流** idx7（POS295），生产 MTP 提交 271，开启诊断后提交 8242。`02bbbf1f…` 上 window、回滚后 eval、NoDraft eval 的 `xn_` 校验值在诊断单行 `lin` 前已不同。|尚未定位第一个出错的算子，也未证明双流 idx29 / idx4 与单流同因。|
|新镜像验证了什么？|§7.26 `2fb44a25…`：6 个 `kDirectSplit1` 实例 PRIV 从 64 B 降到 0，GEN8 通过；ELF PASS2 仍有 206 项（PRIV 14、SMEM 137、ATOM 55）。|未重跑完整 512，不能宣称提速、分叉消失或全表通过。|

**下次先查提交路径。** 固定 doc288、已提交前缀和逻辑位置，同时记录 window 的输入 token、实际接受行数、`keep` 后的位置和最终提交来源。先确认观测本身不改变生产选择，再对齐相同输入行，沿 `window → keep → eval` 找第一处状态差异。不要把被拒草稿行与已提交行直接比较。保留 §7.23.5、§7.25.5、§7.26.5 的原始证据。

**DF2 双槽仍为实验路径。** §7.22.5 的“门后直接返回”是历史状态。当前 `features/grouped-moe/src/seams.cpp:20546–20869` 中，`musa_sym_pp_bgen_step` 会先尝试 `musa_sym_pp_bgen_df2_tiktok`；通过门控后，首拍单行，随后最多 `wlen=2`、`ndraft=1`。每槽 `draft_launch` 后立即 `draft_finish`，再处理下一槽。此前仅有本地静态合同（beatloop 10 项、dual 6 项）通过，未证明异步重叠或双流净收益。

- **待验证的槽位风险**：同文件 `musa_q4_on_read_done`（约 14555 行）按首次绑定的序列 `prompt_seq0` 选择主实例；拍环按活跃列表下标 `idx == 0` 选择主实例，其他下标共用克隆。两者不是同一标识。先检查不同提示词换序、单槽提前结束再补位时，预填充与生成是否始终命中同一实例；函数允许 2–8 个活跃项不等于已支持 8 份独立上下文。
- **验收边界**：保持 `HERD_MUSA_DF2_DUAL` 默认关闭。先在正常 BGEN 入口确认双实例实际命中，检查拒绝回滚、EOS、取消与跨槽 tap/KV 隔离，再与关闭路径逐槽对比。正式测速仍按 §1 的完整 512 口径，作业前重新核验 watchdog 三项。

## 7.28 Wave X49–X55 DFlash-2 根因修复与 Open-Closed 收口（2026-12-19）

> 本节为 2026-12-19 结算账本，不改写 §7.19–§7.27 任何历史数字。本地 `origin/main` 最新提交 **`375f9e7`**（父提交 `f363350` ← `6acbc3e`），`third_party/upstream` **0 脏行**。**注意**：远端最近实测二进制为 `c746259f19079035f24adde6b58997fa`（对应 `f363350` + `eval_all_logits` `g1_ring_before` 修复），**不含** `375f9e7` 的 `G32` 默认改回 `0` 与 `g0_n_taps < n_taps()` 镜像条件；且 **`172.24.14.181` GPU1 当前处显存泄漏态（`4482/16335 MiB`），下次任何 GPU 作业前必须先执行 `sudo /usr/local/sbin/watchdog-hard-reboot`**。

### 7.28.1 已闭合交付（`C-D19`，本地 68/68 + `verify_modules` 21/21）

1. **Bug #1 — Tap 特征源与层偏移错位（`seams.cpp`）**：对照 SGLang `#55681` / llama.cpp `#33695` / `RadixArk/Qwen4-35B-A3B-Dflash2`，真实训练特征为 `[20, 24, 28, 32, 36]` 层（`il + 1`）经 `hc_attn` 混合归一化后的注意力输入 `xn_`，而非上游 `qwen4.cpp` 在 `[19, 23, 27, 31, 35]` 层 `layer_tail` 采的 `hc_mean(r_)`。已切为 `HERD_MUSA_DF2_TAP_MODE=attn_mix` 默认开启（覆盖双卡跨卡 `g0_taps` 与单卡）。
2. **Bug #2 / #4 / #4B / #4C / #6A / #16（`seams.cpp`）**：
   - `musa_df2_maybe_capture_attn_tap` 改为 `noexcept` fail-closed（防析构抛异常触发 `std::terminate`）；
   - `musa_df2_stage_landing_to_ring` 异步 D2H 后补 `cudaStreamSynchronize(st)`（消 `copy_seq` H2D 竞态）；
   - `musa_q4_on_eval_done` 加 `g0_eval_scattered` 追踪与 `!in_read_ && n > kMaxRows` 精确检查 `(g0_n_taps < n_taps() ? g1_ring_before : true) && (g0_n_taps == 0 || g0_ring_before)`；
   - `musa_sym_pp_bgen_df2_tiktok` 补 burst 末拍与 `drain_slot` 存活槽末拍 `slot_df2->context(...)` 刷盘，`backup` 越界改为 fail-closed `abort_beat`；
   - `HERD_MUSA_DF2_DUAL=1` 修复 solo `GEN` 0 drafts、`from>=1→to==0` 保守清 `df2_ring_seq0_valid_hi = 0`、`on_reset` 清 `df2_seq_owner[slot] = -1`、`musa_df2_route_for` 禁 `bound_ == 0` 盗槽、`musa_q4_guess_block` 增量回放守卫 `df2_pending_n_ <= 0 && pos_ > seq0_last_pos`。
3. **Bug #7（`musa_fast_dflash2.hip`）**：`select`、`gqa_attn_0spill`、`splitk_part/merge`、`quant_chunk2048_g32` 全切原生单指令 SFU（全文件 `__MUSA_ARCH__` 路径零软件数学、零 `__shfl`、零 atomic），`select` `succ_cb` 改 `2×uint4` 合并加载（屏障 `4→1`），`norm_rope`/`kv_ring` 树规约屏障 `7→2`，`ingest_context` 在 `N==2048` 融合 `rms_norm_quant`。
4. **ELF `.note` 实证（`f4576280` `decode.cu.o`，`mp_21`）**：4 B `u8g32_c64_souter_smemb_n8_1<true/false>` **`46 VGPR / 1,440 B SMEM / PRIV=0 / ATOM=0`**（满 4-Cluster）；5 枚 `u8g32` 量化核 `21–34 VGPR / 2,068–2,100 B SMEM / PRIV=0 / ATOM=0`；`norm_rope_qkv_split` `29 VGPR / 1,044 B`、`kv_ring_write_fused` `44 VGPR / 1,044 B`（均为 0/0）；`fast_df2_select{,_d}_kernel` `76 VGPR / 2,136 B / 0 / 0`（单 CTA 串行）。

### 7.28.2 同二进制 `x55_ab` 真机实测总表（`c746259f`，`--window 8 --draft-vocab 248320`, 128 tok，真实 `strata_tokenizer`）

单流 `B=1` `PROF_AVG`（`n=109`）：

| 配置 | `total` | `ingest` | `layers` | `head` | `topk_sel` | `math` | `code` | `doc288` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P0` `per-row U8`（`375f9e7` 新默认）** | **`6.311 ms`** | `0.827` | **`3.678`** | `1.340` | `0.465` | `70.9% / 80.45` | **`75.0% / 90.48`** | **`64.7% / 66.96`** |
| `P1` `4B U8_G32`（opt-in `=1`） | `7.651 ms` | `1.108` | `4.714` | `1.364` | `0.464` | **`75.6% / 81.23`** | `71.2% / 86.20` | `62.9% / 63.21` |

双流 `B=2` 同二进制公平对决（`~/.cache/herd_tmp_bak/x55_ab/run.log`）：

| 臂 | 语域 | 配置 | 接受率 (`s0 / s1`) | `steady_tps` | `wall_s` |
|---|---|---|---:|---:|---:|
| **`M0`** | **`math+code`** | **原生 `MTP --lookup 0` (`s22`)** | — | **`143.43 tok/s`** | **`1.77 s`** |
| `M1` | `math+code` | 原生 `MTP --lookup 3 + SUFFIX=1` | — | `135.69 tok/s` | `1.87 s` |
| **`M2`** | **`doc_288`** | **原生 `MTP --lookup 0` (`s22`)** | — | **`125.70 tok/s`** | **`2.02 s`** |
| `M3` | `doc_288` | 原生 `MTP --lookup 3 + SUFFIX=1` | — | `121.62 tok/s` | `2.09 s` |
| `M4` | `repeat` | 原生 `MTP --lookup 3 + SUFFIX=1` | — | `122.72 tok/s` | `2.07 s` |
| `B4` | `math+code` | `DF2_DUAL` (`solo→BGEN`, `4B G32`, `nd=3`, `s22`) | `78.4% / 82.4%` | `106.56 tok/s` | `2.38 s` |
| `DF2_s22` | `math+code` | `DF2_DUAL` (`4B G32`, `nd=3`, `s22`) | `73.7% / 82.4%` | `101.37 tok/s` | `2.51 s` |
| `DF2_s24` | `math+code` | `DF2_DUAL` (`4B G32`, `nd=3`, `s24`) | `70.3% / 85.7%` | `98.25 tok/s` | `2.59 s` |

*(补充前轮 `x52/x53` 聊天模板版实测：`DF2_DUAL` `nd=3`, `GRAPH=0` 达 **`127.21–127.95 tok/s`**，`GRAPH=1` 跌至 `91.70 tok/s (-28%)`；`nd=4/5/6` 跨入 `r8` 半空悬崖跌至 `95.45/102.49 tok/s`，`nd=7` 回升 `107.66 tok/s`。）*

### 7.28.3 Open / Closed 清晰盘点（严守零 `sorry` 铁律）

- **CLOSED — DELIVERED（新增 `C-D19`）**：Bug #1 `attn_mix` tap（默认 ON）、Bug #2/#4/#4B/#4C/#6A/#16 生命周期与同步闭环、Bug #7 全 SFU 核瘦身、`375f9e7` 默认收回 `G32=0`/`GRAPH=0`。
- **OPEN（保留 `O-24` 及既有 OPEN，均未满足零 `sorry` 证伪门槛）**：
  1. **`DF2_DUAL` 双流 `B=2` 反超原生 `MTP --lookup 0`**：当前默认 OFF；待测 `per-row` `DF2_DUAL` + `--draft-vocab 32768/65536` + 压缩 `dr < 2.5–3.0 ms`（`nd=3/7` 避开 `nd=4/5/6` 悬崖）与 `repeat` 语域。
  2. **`--layer-split 25/26` 有效真机对比**：`x55` 中 `split=25` 因默认 `2400 MiB` reserve 回退 `5990/6400` 专家且异常退出（致 GPU1 泄漏），待硬复位后带 `HERD_MUSA_U4_RESERVE_MIB=1024` 确认 GPU0 装满 `6400/6400` 重测。
  3. **`HERD_MUSA_FAST_DF2_G32` 变种**：`G=32` 默认 OFF；`G64/G128` 与仅 `fc.weight` 分组未测。
  4. **`HERD_MUSA_FAST_DF2_GRAPH` 变种**：双流默认 OFF（跨流排空 `-28%`）；单流/无争用流未单测。
  5. **`TP+EP=2` 合并 `a+b=16` / 树状父指针验证 / 纯血 `EP2 + 非专家 PP2`**：`TP+EP=2` 仅测过 `wlen=2` 输给 `PP=2`（重复 `GR+Router 16.2 ms` + `BAR2 3.8 ms`）；`gdn_leap`/`attention_overhaul` 暂无树形父指针索引；`纯血 EP2 + 非专家 PP2` 未建原型（预计多 80 次同步 BAR2 且总活跃专家字节不变）。
  6. **既有 §7.23 / §7.26 未决项不变**：完整 512 一致性（idx 7/29/4）、`xn_` 算子级根因、双流逐槽 512 性能门、ELF PASS2 剩余 206 项债务、`375f9e7` 远端重编验收。
- **CLOSED — FALSIFIED（未新增条目）**：本轮均为工程实测对比与特定配置负收益，按 §6.4 铁律**不新增**任何 `CF-*` 条目。

### 7.28.4 证据与复跑前置条件

- 持久化证据目录（远端）：`~/.cache/herd_tmp_bak/x55_ab/`（`run.log`, `run_ab.py`, `*.err`）。
- 本地提交：`6acbc3e` → `f363350` → **`375f9e7`**（`origin/main`）；本地 12 套 DF2 单测 **68/68 OK**、`tools/verify_modules.py` **21/21 PASS**。
- 远端 `172.24.14.181` 恢复命令（下轮必先执行）：`sudo -n /usr/local/sbin/watchdog-hard-reboot` → 核验双卡 `14196/16335 MiB` 与 watchdog 三项为真。

## 7.29 Wave X56 阶段 0 远端恢复 + 7 项本地大杠杆实现与单测绿灯记录（2026-12-19）

> 本节只记录已结算的阶段 0 远端恢复与本地静态/oracle 验收结果，不改写 §7.19–§7.28 任何历史数字。本地 `HEAD` 为 `375f9e7`（工作区含以下 7 个未提交源码修改），`third_party/upstream` **0 脏行**。**重要边界**：由于远端 SSH 权限被连续拒绝 3 次（`side-6`/`side-12`/`side-22`），本轮 7 项 Wave X56 本地改动**尚未**在 `172.24.14.181` 上执行远端编译、ELF 审计、H-a 隔离、`KL` 数值核验与完整 512 双流真机基准；在运行 `tools/run_wave_x56_remote_verify.py` 取得实机结果前，不得将任何本地绿灯外推为真机达标。

### 7.29.1 阶段 0 远端恢复与基线就绪（`172.24.14.181`）

- **硬复位与看门狗核验**：执行 `sudo -n /usr/local/sbin/watchdog-hard-reboot`（未走软重启），SSH 恢复后看门狗三项全绿（`frp_ssh_watchdog=active`、`watchdog0_state=active`、`last_probe_ok=true`）。
- **双卡显存与内核日志**：双卡恢复至 **`14196/16335 MiB`**（`can01=1`、`can10=1`、`enable01=0`、`enable10=0`）；复位后 `dmesg` 为 `Oops=0`、`MMU_FAULT=0`、`MTGPU_Card_ID=0`、`WARNING=1`（smoke 后 `WARNING=47`）。
- **`375f9e7` 单次编译与 Smoke**：同步 `musa_fast_dflash2.hip`（md5 `a861ee60c282087b4452d382ce5a803a`）与 `seams.cpp`（md5 `ac06f0c5f268c50293172fa77fb4e231`），`ninja -n` 3 步（无 `iq_kernels.cu` 重编），单次 `ninja` `BUILD_RC=0`（`153.95 s`，日志 `/tmp/x55_375f9e7_build.log`），远端就绪二进制 `build/musa-mp21/upstream/strata-poly` md5 **`38bdb73d4b5724c0606aed06d25cfbed`**（替换旧 `c746259f19079035f24adde6b58997fa`）。`warmup16 GEN8` smoke 通过（`load_s=42.9`、`prompt_16_ms=608`、`gen_8_ms=122`、`gen_8_tps=65.5`、`drafts_accepted="3 of 3"`、`experts="10496 of 10496"`、退出码 `0`，显存回落 `14196/16335 MiB`）。保留全部既有远端证据目录（`/tmp/herd512_r4/`、`~/.cache/herd_tmp_bak/x44_512_f6d37168/`、`~/.cache/herd_tmp_bak/x55_ab/`、`/tmp/x44_*`）。

### 7.29.2 7 项本地大杠杆源码改动（均未同步远端）

| 文件 | 本地 MD5 | 核心改动 | 对应本地单测 |
|---|---|---|---|
| `features/grouped-moe/src/musa_fast_dflash2.hip` | `6d5c35833ba0baf46d54a2b44d5d0d86` | **O-24 L2+L5**：5 层草稿体 `eff_rows = std::min(nd + 1, B)` 动态行（53 处替换），尾端严格保 `nd`；`ingest_context` 在 `!sw.use_u8_g32 && N==2048` 接入融合 `fast_df2_rms_norm_quant_u8_kernel` | `musa_wave_x56_df2_dyn_rows_test.py` |
| `features/grouped-moe/src/seams.cpp` | `b2469ea826779e54b725912cf7e15945` | **O-24 L4 + `fb_dr` + `kDr1Dst`**：移除 `if (launched)` 处无条件阻塞 `df2_finish_guess(cur, true)`（仅 `if (more_beats)` 需下一拍 `stage0(cur)` 时同步，保留退出清理/seq 绑定/`df2_owner_poison`）；`fused_steps_ok > 0` 记 `Draft::drbt`；`kDr1Dst` 改 `dr0_dst + 1` | `musa_wave_x56_df2_dual_overlap_test.py` |
| `features/grouped-moe/src/imma_gr_u4_asym.hip` | `a02ccc257bfecffa62e80e40449f2cfe` | **O-12**：`128cta`/`64cta` `rN` 核各移除 9 处 `__shfl_xor_sync`，切 0-shfl SMEM 树规约（`2104 B` / `2616 B`，均 `<=3072 B`，0 ballot/vote/atomic） | `musa_wave_x56_o12_asym_r2_test.py` |
| `features/grouped-moe/src/imma_u4_experts.hip` | `0e71dc13833ad05f2f800c47ea4f9623` | **O-23 Experts + `rows=3/4`**：`decode_down_fw512_r256_inline_q512` 切 `U4Red256Smem`（`1664 B`）；`u3_g256_dense_r8_argmax` 22 处 `__shfl_xor_sync` 切 SMEM 规约（`2752 B`）；`dense_256cta_on` 放宽至 `cx.rows >= 3`（`n_pad <= 16384`） | `musa_wave_x56_o23_experts_rows34_test.py` |
| `features/turboquant-kv/src/attention_overhaul.hip` | `5f629f64e2acc8362fabae99344f6eb2` | **O-23 Attn Overhaul**：`ov_saw_skinny_window2_hot` MUSA 路径 8 处 `__shfl_*` 切 0-shfl SMEM 规约（total `2536 B <= 2540 B` 静态断言，`__launch_bounds__(256, 4)`） | `musa_wave_x56_o23_attn_overhaul_test.py` |
| `features/grouped-moe/src/imma_repack.hip` | `628d144616ef0e71a99e21f2dad3e2b9` | **O-23 Repack GDN**：3 个 MUSA 核（`inline_gdn_conv_r2` 24×、`seqs4_rN` 17×、`serp_r2` 14×）`__shfl_xor_sync` 切 SMEM 树规约（复用 `sx[0..63]`，全部 0 额外 SMEM：`2112 B` / `2112 B` / `2112 B`） | `musa_wave_x56_o23_repack_test.py` |
| `features/leapquant-v3/src/gdn_leap.hip` | `f6bac22489e2787c435d7dbadea59519` | **GDN `rows=3/4`**：3 个 MUSA GDN 核 `FIXED_ROWS` 由 `{0, 2}` 扩至 `{0, 2, 3, 4}` 并补齐宿主分发与实例化（保留 `0/2` 与 `dparity` 2-bank 边界） | `musa_wave_x56_gdn_rows34_test.py` |

### 7.29.3 本地验收、历史回归说明与待远端验证项

- **本地单测与模块守卫**：全部 **7 套** `musa_wave_x56_*_test.py` 合跑 **`40/40 OK`（`3.088 s`）**；`python3 -B tools/verify_modules.py` **`21/21 PASS`**；`third_party/upstream` 0 脏行。已准备一键远端验证脚本 `tools/run_wave_x56_remote_verify.py`（`--dry-run OK`，0 SSH 连接）。
- **既有历史测试备注**：`imma_repack.hip` 去除 `s_red[64]` 并复用 `sx[0..63]` 后，`serp_r2` 与 `seqs4_rN` 的 SMEM 均已恢复至 **`2112 B`**（`test_live_r1_s4a_warp0_ba_and_serpentine` 恢复 PASS，`R2_SEQS4_KERNEL_HW_LAWS` 消除）。`musa_wave_m10s4_gdn_o07_serp_seqs4_wor4_test` 当前为 **`11/13` 测试方法 PASS / `2` 项非 SMEM 遗留失败**（`R2_SEAMS_SEQS4_EXPORT_AND_ENV`：`herd_imma_gdn_mixed2_conv_gates_seqs4` 门控；`R2_LEAP_KERNEL_INLINE_L2_TEMPLATE` 与 `R2_LEAP_SEAMS_ADMISSION_AND_FALLBACK`：`not_cohort`）。
- **待远端真机执行（未运行，不得外推通过）**：同步上述 7 文件至 `172.24.14.181` 后单次 `ninja` 编译 → ELF 两遍审计（`VGPR/SMEM/PRIV/ATOM`） → H-a 隔离（含 `HERD_MUSA_LAYER_DUMP_POS=295` 核查） → 质量门（`mean KL <= 0.01`、`max KL <= 0.1`、`top-1 >= 0.95`） → 完整 512 双流 `B=2`（`--lookup 0`）逐槽吞吐与一致性验收（目标 `>=100 tok/s` 每槽）。

### 7.29.4 Wave 11–20 远端真机编译、ELF 审计、候选 A/B 与完整 512 阶段记录（2026-12-19）

> 本节记录 `§7.29.3` 后续实际完成的远端 `172.24.14.181`（2× MTT S80 `mp_21`）真机编译、ELF 审计、`H-a` 复核、Wave 11–20 候选 A/B 扫描与阶段性完整 512 实测结果，不改写 `§7.19–§7.29.3` 任何历史数字。

#### 1. 最终二进制、源码 MD5 与 ELF 两遍审计

- **远端最终二进制**：`strata-poly` md5 **`79b59c0c0f08757139576fcf16e4382c`**（`42 s` 增量编译，`BUILD_RC=0`，未重编 `iq_kernels.cu`）；`poly_logits_dump` md5 **`ebf5a6e885a4ef99ee2a57b37cee46aa`**。
- **最终改动文件 MD5（8 份）**：`seams.cpp` `7dcc7f06d53cdd2c10eb90c09ad013ef`、`attention_overhaul.hip` `5c8dd85b2df0bc9348413f44bc12c1dd`、`imma_u4_experts.hip` `0cbfb7d9a8c7b71ae228e62bce80a8dd`、`grouped.hip` `e1bef5fa493b4a0b852ee245a5c35bda`、`musa_fast_dflash2.hip` `bca32d36283edc5639f21c610434ef0f`、`imma_gr_u4_asym.hip` `a02ccc257bfecffa62e80e40449f2cfe`、`imma_repack.hip` `628d144616ef0e71a99e21f2dad3e2b9`、`gdn_leap.hip` `f6bac22489e2787c435d7dbadea59519`。
- **ELF 审计**：所有核均为 `PRIV=0`、`ATOM=0`。
  - `ov_saw_skinny_window2_hot<true>`（`ColdDp4a=true`）：SMEM `3080 B -> 3048 B`（`<= 3072 B`，`VGPR=94`）；`<false>`：SMEM `2536 B`，`VGPR=89`。
  - `fast_df2_rms_norm_quant_u8_kernel`：`VGPR=26`，SMEM `1076 B`。
  - `imma_gr_up_gate_mean_u4_asym_128cta_rN_128`：`VGPR=17..45`（`<= 48`），SMEM `1056..2292 B`。
  - `imma_u3_g256_dense_r8_argmax`：`VGPR=132`，SMEM `2772 B`。
  - `imma_u4_moe_decode_down_fw512_r256_inline_q512`：`VGPR=52..57`，SMEM `1684 B`。

#### 2. `H-a` 隔离与层导出副作用验证

- 在 `--no-graphs --lookup 0 --layer-split 22`、`HERD_MUSA_LAYER_DUMP_POS=294` 条件下，`pos=294` 处 120 个 key 中仅 `(dev=0, il=0, moe_out)` 与 `(dev=0, il=21, moe_out)` 存在差异（118/120 一致）；其中 `(dev=0, il=21, moe_out)` 已确认属 layer-dump 在 `allow_defer==false && n==2` 时触发 `zerosync_combine_kernel<2>` 的观测副作用，已在 `seams.cpp:3464` 的 `can_down_combine` 补齐 `HERD_MUSA_LAYER_DUMP_POS` 静态守卫。
- 关闭 `HERD_MUSA_MOE_DOWN_COMBINE=0 + HERD_MUSA_MOE_DEDUP_SUBR2=0` 后，`MTP vs ND` 24 tokens **100% 一致**（`stdout_match_24_tokens: true`）。

#### 3. 双流 `B=2` 候选大杠杆 A/B 扫描（`128 tok --lookup 0 --layer-split 22 doc_288`）与仓库 4 项原创 SOTA 核验

- **Wave 18 基线（`base`）**：`steady_tps=126.41 tok/s`、`beat_ms=13.074`、`wait_st1_ms=10.887`、`wait_dr_ms=1.669`、`st0_enq_ms=0.149`、`acc_pct=67.969`（`87/128`）、`wall_s=2.009`。
- **O-24 `DF2_DUAL`（含 L2/L4/L5 + 词表裁剪 + `s25`）**：`83.93–87.03 tok/s`（`s22=87.03/83.93`、`s25 v65k=65.79`、`s25 v32k=63.45/67.07`），淘汰。
- **O-12 `GR_U4_ASYM`**：`g128=113.83 tok/s`（`-9.8%`）、`g64=109.68 tok/s`（`-13.1%`），淘汰。
- **`HERD_MUSA_U3_EXPERTS=main`**：`s22=120.08`、`s23=120.00`、`s24=118.71 tok/s`（单流 `69.77/70.95/74.44 tok/s`，省约 `3.6 GiB` 显存），`B=2` 淘汰。
- **`U4_split` 扫描**：`s20=115.35`、`s21=120.15`、`s22=125.00`、`s23=124.96`、`s24=118.48 tok/s`。
- **MoE 动态剪枝（`TOPK` / `PROB_THRESH`）**：`k6=127.45`、`k5=132.71`（另一轮因 `fb_dr=128` 跌至 `78.16`）、`k4=107.40`、`t04=113.65`、`t06=127.77`、`t08=118.86`。KL 质量门（`doc_288_a[48:64]`，16 样本，词表 `248320`，`poly_logits_dump + compare_logits.py`）均 FAIL：
  - `k6`：`mean KL=0.0294835523`（`>0.01` FAIL）、`max KL=0.0942685103`、`top-1=16/16 (1.0)`。
  - `k5`：`mean KL=0.0239331489`（`>0.01` FAIL）、`max KL=0.102610013`（`>0.1` FAIL）、`top-1=15/16 (0.9375 < 0.95` FAIL）。淘汰。
- **原生多步 `wlen=3/4` 与 `GPU0_DRAFT`**：
  - GPU1 串行：`wlen=2=125.96`、`wlen=3 EMA=116.74/117.14`（`beat=16.218–16.268 ms`，`acc=59.701%`）、`wlen=3 forced=108.04`（`beat=18.609 ms`，`acc=52.049%`）。
  - `HERD_MUSA_B2_GPU0_DRAFT=1 + HERD_MUSA_U4_RESERVE_MIB=1024`（6 臂全部激活，`gpu0_free=1797/2675/3120 MiB`）：`wlen=2 s22/s20/s19 = 86.64 / 90.52 / 96.44 tok/s`、`wlen=3 EMA/forced s22 = 87.47 / 96.42 tok/s`、`wlen=4 s22 = 85.41 tok/s`（`wait_dr=11.699 ms`，`acc=41.846%`，`fb_dr=76`）。均低于基线，保持默认 OFF。
- **剩余 3 项 0-ULP Opt-in 开关**：
  - `HERD_MUSA_GR_SINGLEPASS_DOWN=1`：`108.66 tok/s`（`-14%`，`beat=15.249 ms`，`wait_st1=12.884 ms`，`REJECT_REGRESSION`）。
  - `HERD_MUSA_GR_64CTA_FUSE=1`：`119.22 tok/s`（`-5.7%`，`beat=13.888 ms`，`wait_st1=11.618 ms`，`REJECT_REGRESSION`）。
  - `HERD_MUSA_GDN_VSPLIT_WO=4`：`126.44 tok/s`（`+0.02%`，`beat=13.563 ms`，`wait_st1=11.258 ms`，`acc=78.906%`，`REJECT_SLOWER_BEAT_AND_TOKEN_DRIFT`）。
- **仓库 4 项原创 SOTA 优化现状**：`SAW4K4V`（`HERD_TQ_KV=saw4k4v`）与 `LeapQuant V3`（`HERD_LEAP=1`，`C-D05`）默认已开启；`BFLA`（当前 `bfla_prefill.hip` 尚缺 `__MUSA_BUILD__` 适配）与 `HachiWare`（当前 Qwen4 MUSA 路径尚需 `--no-graphs` 与 graph/decode 适配）待完成 MUSA 移植后纳入评测；后续仍可结合 MTP / DFlash / Copy 等手段继续攻关。

#### 4. 完整 512 验收（二进制 `79b59c0c0f08757139576fcf16e4382c`）与收尾卫生

- **`Swift-Qwen4-35B-A3B-UD-Q4_K_XL`**（`/tmp/x56_full512/q4kxl`，`--layer-split 22 --lookup 0`，`HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft HERD_LEAP=1 HERD_TQ_KV=saw4k4v HERD_MUSA_B2_SUFFIX_MTP=0`）：
  - `FULL_MATCH`：`[(512,512,7), (512,512,29), (512,512,4)]`（与历史 `§7.23.3` 首差位置一致，完整 512 一致性仍未达标）。
  - `operandsmtp`：`rc=0`，`COMPLETE_COUNTS=[512,512,512]`，`n=[511,511,511]`，`tps1=87.878`，`b2_wall_s=7.71`，`b2_wall_tps=132.52`，`per_slot_tps=[87.878, 60.644, 71.278]`，`tps2_combined=121.289`，`g1_acc=47.5% (335/705)`，`p95_ms=[37.294, 29.522, 27.017]`，`sum_ms=[5814.88, 8426.18, 7169.16]`，`vram_after=[14196, 16335]`。
  - `operandsnd`：`rc=0`，`COMPLETE_COUNTS=[512,512,512]`，`n=[511,511,511]`，`tps1=50.087`，`b2_wall_s=11.24`，`b2_wall_tps=90.92`，`per_slot_tps=[50.087, 42.788, 45.449]`，`tps2_combined=85.497`，`p95_ms=[20.436, 22.216, 22.094]`，`sum_ms=[10202.15, 11942.59, 11243.41]`，`vram_after=[14196, 16335]`。
- **遗留模型 `Qwen4-35B-A3B-UD-IQ2_M-merged.gguf`**（`/tmp/x56_full512`）：`operandsmtp` `rc=0`，`COMPLETE_COUNTS=[512,512,512]`，`b2_wall_tps=131.79`，`per_slot_tps=[61.995, 60.248, 69.441]`，`tps2_combined=120.495`，`g1_acc=42.5% (207/487)`。
- **收尾卫生**：`strata_poly_procs=NONE`、`gpu0_vram_mib=[14196,16335]`、`gpu1_vram_mib=[14196,16335]`、`watchdog_service=active`、`watchdog0_state=active`、`last_probe_ok=true`、`consecutive_failures=0`、既有远端证据目录保留完好（`/tmp/herd512_r4/`、`~/.cache/herd_tmp_bak/x44_512_f6d37168/`、`~/.cache/herd_tmp_bak/x55_ab/`、`/tmp/x44_*`、`/tmp/x56_full512/`）。
- **阶段小结**：`--lookup 0` 口径下 `B=2` 完整 512 实测每槽 **`60.644 / 71.278 tok/s`**（合计 `121.289 tok/s`，`wall_tps=132.52`），距每槽 `>=100 tok/s` 目标仍有差距，待继续推进 BFLA / HachiWare MUSA 适配及 MTP / DFlash / Copy 等手段。

#### 5. Wave 19 逐算子剖面（二进制 `fb93ae0d2bc40ac0b12119422406b637`，2026-12-19）

- **改动与构建**：在 `features/grouped-moe/src/seams.cpp`（md5 `b0a2c8e0e302d9bfa8f7e8233596e9b8`）加入一次性 `do_prof_w0` / `do_prof_w1`（`HERD_MUSA_PROFILE_STAGE=3 && t in {2,3,4}`，每个 `t` 第 5 次调用触发；修复 `:9877` 与 `:10094` `std::fprintf` 字面换行）。远端单文件增量编译 `BUILD_RC=0`（`41 s`），二进制 md5 **`fb93ae0d2bc40ac0b12119422406b637`**。
- **真机实测（`w19_prof_b2_128`，`/tmp/x56_full512/q4kxl/arms.py`，两次运行均 `rc=0`）**：
  - Run 1（`b2_288=125.43 tok/s`，`wall=2.02s`）：
    - `[herd-prof-w0] t=2 lo=0 hi=22 total=23.525 gdn=10.236 qsa=4.071 moe=4.073 ltail=0.395`
    - `[herd-prof-w1] t=2 lo=22 hi=40 total=17.772 gdn=6.063 qsa=3.582 moe=3.223 ltail=0.295 lmhead=1.217`
    - `[herd-bgen-prof]` main（`beats=128 timed_beats=127`）：`acc=69.531% (89/128) drw2=88 fb_dr=40 wait_st1=11006.753us emit_keep=30.472us wait_dr=1562.890us st0_enq=308.687us beat=13305.736us`
    - `[herd-bgen-prof]` tail（`beats=21`）：`acc=80.000% (16/20) drw2=14 fb_dr=6 wait_st1=11357.652us emit_keep=46.166us wait_dr=1418.399us st0_enq=462.944us beat=13760.550us`
  - Run 2（`b2_288=125.53 tok/s`，`wall=2.02s`）：
    - `[herd-prof-w0] t=2 lo=0 hi=22 total=20.569 gdn=8.548 qsa=3.514 moe=4.245 ltail=0.454`
    - `[herd-prof-w1] t=2 lo=22 hi=40 total=17.570 gdn=6.323 qsa=3.551 moe=3.334 ltail=0.295 lmhead=1.208`
    - `[herd-bgen-prof]` main：`acc=69.531% (89/128) drw2=88 fb_dr=40 wait_st1=10930.047us emit_keep=39.448us wait_dr=1543.475us st0_enq=309.137us beat=13272.893us`
    - `[herd-bgen-prof]` tail：`acc=80.000% (16/20) drw2=14 fb_dr=6 wait_st1=11281.784us emit_keep=45.788us wait_dr=1484.643us st0_enq=496.228us beat=13760.550us`
- **瓶颈分布（Run 2 显式段占比）**：GPU1 `gdn=6.323 (~43%) > qsa=3.551 (~24%) ≈ moe=3.334 (~23%) > lmhead=1.208 (~8%) > ltail=0.295 (~2%)`；GPU0 `gdn=8.548 (~51%) > moe=4.245 (~25%) > qsa=3.514 (~21%) > ltail=0.454 (~3%)`。
- **收尾卫生**：双卡显存回落 `{0: [14196, 16335], 1: [14196, 16335]} MiB`，`mthreads-gmi` 无残留进程，watchdog 三项正常。日志位于 `/tmp/wm10s2s4_w19_prof_b2_128.err`。

#### 6. Wave 20 HERD_MUSA_QSA_FP16_KV=1 真机实测（二进制 `fb93ae0d2bc40ac0b12119422406b637`，2026-12-19）

- **B=2 128-tok A/B 与确定性（`doc_288_a+doc_288_b`，`--layer-split 22 --lookup 0 --batch-mtp`，`HERD_MUSA_B2_SUFFIX_MTP=0`，`Swift-Qwen4-35B-A3B-UD-Q4_K_XL`，脚本 `/tmp/wave20_qsa_fp16.py`）**：
  - **Arm A（`HERD_MUSA_QSA_FP16_KV=0`）**：steady_tps=124.96 tok/s，wall=2.033s，beat=13243.102us，wait_st1=10888.587us，wait_dr=1883.729us，acc_pct=67.969% (87/128)，rc=0，vram_after=[14196,16335]。
  - **Arm B1（`HERD_MUSA_QSA_FP16_KV=1`）**：steady_tps=134.41 tok/s（**+9.45 tok/s, +7.56%**），wall=1.890s，beat=12541.955us，wait_st1=10438.185us，wait_dr=1572.397us，acc_pct=75.781% (97/128)，rc=0，vram_after=[14196,16335]。
  - **Arm B2（`HERD_MUSA_QSA_FP16_KV=1`）**：steady_tps=133.95 tok/s（**+8.99 tok/s, +7.19%**），wall=1.896s，beat=12570.302us，wait_st1=10365.059us，wait_dr=1769.436us，acc_pct=75.781% (97/128)，rc=0，vram_after=[14196,16335]。
  - **确定性**：B1==B2 **100% 一致**（slot0=True len=127, slot1=True len=127, first_diff=-1/-1）；A vs B1 首差 slot0=20, slot1=3。
- **完整 512 校验（`HERD_MUSA_QSA_FP16_KV=1`，`--layer-split 22 --lookup 0`，`/tmp/x56_full512_qsafp16`）**：
  - **Swift-Qwen4-35B-A3B-UD-Q4_K_XL**（`/tmp/x56_full512_qsafp16/q4kxl`）：
    - operandsmtp：rc=0，COMPLETE_COUNTS=[512,512,512]，tps1=84.031，g1_acc=44.0% (315/716)，b2_wall_tps=131.62（wall=7.76s），slot_tps=[60.334, 76.203]，tps2_combined=120.668，vram_after=[14196,16335]。
    - operandsnd：rc=0，COMPLETE_COUNTS=[512,512,512]，tps1=52.496（vs 基线 50.087 **+4.81%**），b2_wall_tps=95.14（vs 基线 90.92 **+4.64%**），slot_tps=[44.723, 47.560]（vs 基线 [42.788, 45.449] **+4.52%/+4.65%**），tps2_combined=89.363（vs 基线 85.497 **+4.52%**），vram_after=[14196,16335]。
    - FULL_MATCH：[(512,512,43), (512,512,31), (512,512,29)]（较基线 7/29/4 首差显著后移，但仍未全匹配）。
  - **遗留模型 UD-IQ2_M**（`/tmp/x56_full512_qsafp16`）：operandsmtp b2_wall_tps=146.11，slot_tps=[66.156, 73.773]，tps1=72.834，tps2=132.313；operandsnd b2_wall_tps=94.66，slot_tps=[44.506, 47.321]，tps1=52.495；FULL_MATCH=[(512,512,24), (512,512,29), (512,512,3)]。
- **阶段小结与收尾卫生**：`HERD_MUSA_QSA_FP16_KV=1` **确定性 100% 稳定且纯算子加速 +4.5%~+4.8%**（B=2 128-tok 因接受率升至 75.8% 提升 **+7.2%~+7.6%**，512-tok Q4_K_XL MTP 为 `60.334 / 76.203 tok/s`）。远端无残余 `strata-poly` 进程，双卡恢复 `[14196,16335] MiB`，watchdog 三项正常，dmesg 无异常输出（非 root）。

### 7.29.5 Wave X57：BFLA/HachiWare MUSA 0-shfl 适配、4 SOTA 现状与 X13-A/Copy 512 实测（2026-12-20）

- **代码适配与构建（远端二进制 `cd4455490e540cab0109469b3008b77e`）**：
  - `features/turboquant-kv/src/bfla_prefill.hip`（md5 `0d45fe5cac698b41e5f6b358eb34c374`）：在 `#if defined(__MUSA_BUILD__)` 下替换全部 12 处 `__shfl_*`/`atomicOr` 为 0-shfl SMEM 规约（`#else` 保持原样）。两遍 `tools/elf_note_audit.py`：**10/10 kernel `priv=0, atom=0, max smem=2152 B <= 3072 B`**。
  - `features/turboquant-kv/src/hachi_attention.hip`（md5 `8194d35e5a81a7bc854d9011bf63643d`）：在 `#if defined(__MUSA_BUILD__)` 下替换全部 13 处裸 `__shfl_xor`，并在 `hachi_decode_sage_factor` / `hachi_decode_saw_exact` 中复用已有 LDS 消除额外 SMEM 分配（`hachi_decode_saw_tiles<1,80>` 静态 SMEM 由 `28192 B` 降至 **`27680 B <= 28672 B`**）。两遍 `tools/elf_note_audit.py`：**75/75 kernel `atom=0`**。
  - 新增单元测试 `features/turboquant-kv/tests/musa_wave_x57_bfla_hachi_0shfl_test.py`（11/11 PASS），`tools/verify_modules.py` 21/21 PASS，`third_party/upstream` 0 改动。
- **真机 Before/After 实测（2× MTT S80 `mp_21`，`Swift-Qwen4-35B-A3B-UD-Q4_K_XL`，`/tmp/wave22_x13a_sota` 与 `/tmp/wave23_x57_after`，全部 `rc=0`、VRAM 恢复 `[14196, 16335] MiB`）**：
  - **BFLA 真命中（`doc_1280_a` B=1, 64 tok, `--lookup 0`, `HERD_BFLA=1 MIN_KEYS=256 SINK=1 RECENT=1 TAIL=0`）**：命中全部 10 个 QSA 层（layers 3..39）；After `steady_tps=53.27`（`wall=1.183s`）vs Before `53.34`（`wall=1.181s`）；同条件 dense 对照 `arm_d0_dense_ctrl` `steady_tps=59.32`（`wall=1.062s`）。
  - **HachiWare 真命中（`doc_288_a+b` B=2, 128 tok, `--lookup 0`, `HERD_HACHI=1 MIN_KEYS=256 SINK=32 RECENT=32`）**：After `steady_tps=104.74`（`beat=15.314ms`, `acc=74.219%`）vs Before `107.43`（`beat=15.013ms`, `acc=68.75%`）。
  - **X13-A / Copy+FP16 KV（`doc_288_a+b` B=2, `--lookup 3`, `HERD_MUSA_QSA_FP16_KV=1`）**：
    - `128 tok`：`B2_SUFFIX_MTP=0` **`134.03 tok/s`**（`beat=12.574ms`）vs `B2_SUFFIX_MTP=1 WLEN=6 STEPS=1` `124.95 tok/s`（`beat=13.547ms`）vs `WLEN=8 STEPS=2` `119.58 tok/s`（`beat=17.908ms`）。
    - **完整 `512 tok`（`arm_f_copy_fp16_512`, `B2_SUFFIX_MTP=0`）**：`counts={0:511, 1:511}`, `wall=7.780s`, **`steady_tps=131.36 tok/s`**, `slot0=60.12 tok/s` (`8515.6ms`), **`slot1=75.94 tok/s`** (`6742.0ms`), 4 段 128-beat 接受率 `75.78% -> 79.69% -> 83.59% -> 85.94% -> 100%`, `beat=12.53–12.86ms`。
- **4 项 SOTA 现状与 Wave X58 架构杠杆锁定**：
  - `SAW4K4V`（已默认开启）与 `LeapQuant V3`（已默认开启，MUSA 默认 `HERD_MUSA_GDN_RAW_FP16=1`，注意 `PackedHead` 结构体 `39504 B/head` 比 raw-FP16 `32768 B/head` 大 `+20.6%`）；`BFLA` 与 `HachiWare` 已完成 MUSA 0-shfl 适配并通过真机全绿验证。
  - **Wave X58 锁定两大架构大杠杆**：
    1. **解耦 `use_pingpong` 与 `b2_suffix_mtp_ready / use_multi_snap`**（`features/grouped-moe/src/seams.cpp:19436,19518,19852-19918`）：消除 `SUFFIX_MTP=1` 与 `wlen=3/4` 强制关闭 ping-pong 导致的 30 MiB D2D `cudaMemcpyAsync` state restore 退化（预计 `+0.9–1.0 ms/beat`, 0-ULP 零风险）；
    2. **GDN 128×128 INT8 + per-row FP16 scale 状态压缩**（`features/leapquant-v3/src/gdn_leap.hip:3159-3828`，`16640 B/head` vs raw-FP16 `32768 B/head`，状态带宽直接 `-49.2%`，0-shfl，opt-in 原型先跑 512-tok KL 门禁）。

### 7.29.6 Wave X58–X61：4-SOTA MUSA 主动优化、`--layer-split 21`、Ping-Pong 解耦与零屏障 INT8 GDN 真机实测（2026-12-20）

- **Wave X59 + Wave X60（4-SOTA 主动优化 + `--layer-split` 扫参，远端二进制 `124a24cea3546d95f1a19b2968ca8dba`，产物 `/tmp/x60_bench/`）**：
  - **SAW4K4V（`features/turboquant-kv/src/saw4.hip`）**：消除全部 8 处 `s_bad` `atomicOr` 改为单向写 `= 1`；两遍 ELF 审计 **29/29 kernel `priv=0, atom=0, max smem=2284 B, vgpr 14..125`**。
  - **BFLA（`features/turboquant-kv/src/bfla_prefill.hip`）**：`BlockRank` 与 `select_rows` 由 `double` 改为 `float` 消除 MUSA FP64 模拟；两遍 ELF 审计 **10/10 kernel `priv=0, atom=0, max smem=2072 B`**，`select_rows` VGPR 由 `115..117` 降至 **`43..45`**，SMEM 减半至 `1092/1124 B`。
  - **HachiWare（`features/turboquant-kv/src/hachi_attention.hip`）**：补充 MUSA `__launch_bounds__`、折叠 `hachi_decode_saw_exact` 5 路 `scan` 为单循环 `#pragma unroll 1` 并消除 `words[4]`/双活 `k0/k1`；两遍 ELF 审计 **75/75 `atom=0`**，`priv!=0` 由 14 降至 6（`hc_scan_slots_mixed` `92 -> 0`、`hachi_decode_skinny` `12 -> 0`、`hachi_eb_reuse_scores` VGPR `254 -> 124`、`hachi_decode_saw_tiles<1>` `priv 40 -> 8`）。
  - **`--layer-split` 扫参与 `DIRECT1_MAX` 证伪**（`QSA_FP16_KV=1, B2_SUFFIX_MTP=0, GDN_INT8_STATE=0, --lookup 3, w11 doc_288_a/b, 512 tok`）：
    - `split 22`：`steady_tps=130.55`（`slot0=59.66 / slot1=75.31`, `wall=7.828s`）；
    - **`split 21`（胜出）**：**`steady_tps=134.40`**（`slot0=61.26 / slot1=71.02`, `wall=7.604s`, `+3.85 tok/s`），`PROFILE_STAGE=3` 流水线不平衡由 `2.222 ms` 压至 **`0.793 ms`**（`GPU0=19.147 ms` vs `GPU1=18.354 ms`）；
    - `split 20`：`steady_tps=128.80`（`slot0=61.91 / slot1=64.40`, `wall=7.935s`）；
    - `HERD_MUSA_QSA_FP16_DIRECT1_MAX=1024` @ `split 21`：**`102.95 tok/s`（`-31.45 tok/s`，实测证伪，保持默认 `0`）**。
- **Wave X58 + Wave X61（Ping-Pong 解耦 + 零屏障 Per-8 INT8 GDN 状态，远端二进制 `759f2d71fbc53ac0f11110c8f6f915be`，产物 `/tmp/x61_bench/`）**：
  - **Wave X61 零屏障 Per-8 INT8 GDN（`20480 B/head`，`-37.5%` 状态带宽，`gdn_leap.hip`）**：较 X58 per-row（`10.575 ms`）提速 `-1.587 ms` 至 `GPU0=8.988 ms / GPU1=7.906 ms`，但 5 个 `INT8=true` 实例化在 `vgpr=124` 处产生 `priv=12..92 B` 溢出，仍慢于 Raw-FP16（`7.627 / 6.533 ms`），且自由生成第 4/5 token 分歧，故保持默认 `HERD_MUSA_GDN_INT8_STATE=0`。
  - **Wave X58 Ping-Pong + multi-snap 解耦 @ `split 21`**（`GDN_INT8_STATE=0, QSA_FP16_KV=1, --draft-vocab 248320, --lookup 3, 512 tok`）：
    - `B2_SUFFIX_MTP=1`：`steady_tps=123.40`（`slot0=56.66 / slot1=91.61`, `371 beats`）；
    - `B2_SUFFIX_MTP=1 + B2_HYBRID_MAX_WLEN=6 + MTP_STEPS=2`：`steady_tps=129.18`（`slot0=59.14` / **`slot1=99.92 tok/s`**, `283 beats`, `wait_dr=3.225~3.448 ms/beat`）。
- **本地回归与远端卫生**：新增/更新单测 `musa_wave_x58_pingpong_multisnap_test.py`、`musa_wave_x58_gdn_int8_state_test.py`、`musa_wave_x59_saw4_bfla_opt_test.py`、`musa_wave_x60_hachi_priv0_test.py`、`musa_wave_x61_gdn_per8_zero_barrier_test.py`、`musa_wave_x5_p1_gdn_pingpong_test.py`（53/53 PASS），`tools/verify_modules.py` 21/21 PASS，`third_party/upstream` 0 脏行；远端收尾均确认 0 残留进程、双卡显存 `[14196, 16335] MiB`、`dmesg` `WARNING` 增量 `0`、watchdog 三项为真。
- **Wave X62 下一步实测杠杆**：验证 `HERD_MUSA_SYM_TP2=1`（Symmetric TP+EP=2 双卡 50/50 切分 + B=2 合批共享权重带宽）与 `--draft-vocab 65536/32768` 草稿头词表裁剪（压缩 `wait_dr=1.65~3.45 ms/beat`，主模型 0 KL 影响）。

### 7.29.7 Wave X63 方向 2（DRW7 k4 2-step + QSA WAVE_CAP + WO4096 R34 Fast）实测与决策（2026-12-20）

- **代码变更与静态 ELF 审计（远端二进制 `cf72739b2191b01231575360e64376bc`，产物 `/tmp/x63_d2_bench/`）**：
  - **D2-1（`seams.cpp`, `musa_bgen_profile.hpp`）**：新增 `sym_pp_draft_rows3_2step_dev_embed_argmax`（`'DRW7'`/`0x44525737`），在 GPU0 `try_drw2s2`、GPU1 `try_hyb_drw2` 与 GPU1 `try_drw2s2` 打通 `kept_cur==4` 路径，并补齐向后兼容 `bp::Draft::drft2` 统计字段，修正 DRFT2 误归类为 `fallback` 的问题。
  - **D2-2（`qsa_fp16_musa.hip`）**：新增 fail-closed 开关 `HERD_MUSA_QSA_FP16_WAVE_CAP`（默认 OFF）。两遍 ELF 审计 `qsa_fp16_musa` **23/23 核 `priv=0, atom=0, smem<=2784 B`**。
  - **D2-3（`imma_u4_experts.hip`）**：新增 fail-closed 开关 `HERD_MUSA_WO4096_R34_FAST`（默认 OFF），将 `imma_u4_c64_fw256_inline_q81_4096_rN_kernel<4>` 开放给 `rows in {3,4}`。两遍 ELF 审计 `inline_q81_4096_rN_k4`：**`vgpr=97, smem=18452 B <= 28672 B, priv=0, atom=0`**。
- **真机 512-tok A/B 实测（`split=21, HERD_MUSA_QSA_FP16_KV=1, --lookup 3, 512 tok`，注意环境开关为 `HERD_MUSA_B2_MTP_STEPS=2`）**：
  - `ArmA_wlen2`（`SUFFIX_MTP=0`）：`steady_tps=132.01 tok/s`（`slot0=60.27 / slot1=69.69, wall=7.742s, beat=13.31ms, drw2=88, fb_dr=40, wait_dr=1.70ms`）；
  - `ArmB_hyb6_base`（`SUFFIX_MTP=1, HYBRID_MAX_WLEN=6, B2_MTP_STEPS=2`）：`steady_tps=132.13 tok/s`（`slot0=60.28 / slot1=95.23, wall=7.735s, beat=18.25ms, drw2=98, drbt=28, fb_dr=2, drft2=0, wait_dr=3.19ms`），`fb_dr` 由 40 锐减至 **2**；
  - `ArmC_hyb6_qsa_wcap`（`HERD_MUSA_QSA_FP16_WAVE_CAP=1`）：`steady_tps=121.98 tok/s`（`-10.15 / -7.68%` vs ArmB，分叉 `[26, 44]` 压低接受率）→ **实测证伪，保持默认 OFF**；
  - **`ArmD_hyb6_wo4096`（`HERD_MUSA_WO4096_R34_FAST=1`）**：**`steady_tps=135.34 tok/s`**（**`+3.21 / +2.43%`** vs ArmB，`slot0=61.69 / slot1=92.55, wall=7.551s`, **`beat 18.25 -> 17.55 ms`**，分叉 `[30, 44]`）→ 有效提速，待 teacher-forced KL/top-1 门控（`mean KL <= 0.01, max KL <= 0.1, top-1 >= 0.95`）验证通过后再决定是否默认 ON；
  - `ArmE_hyb6_both`：`steady_tps=122.53 tok/s`（`slot0=56.30 / slot1=96.64`）。
- **收尾卫生与下一步**：`residual_proc=0, p2p_free_mib=[14196, 16335], vram_free_mib=[16384, 16384], dmesg_warning_delta=0`，watchdog 三项绿灯。Wave X64 全面聚焦 PP=2 主线上的方向 1 真正大杠杆（O-12 `hc_*` 分组 U4 + 3-launch `finish_up_128cta`、B=2 4C U3 路由专家复测与边缘层保护、以及 GDN 7.758ms 带宽突破）。

### 7.29.8 Wave X64 & Wave X65：方向 1/方向 2 真机验收、2-pass ELF 破 48V 墙与「缺钢铁人 vs 物理极限」定界（2026-12-20）

- **Wave X64 真机实测（远端二进制 `3d3ff1441e885c0d9aee447daba2b000`，产物 `/tmp/x64_d1ah_bench/`，`split=21, QSA_FP16_KV=1, --lookup 3, 512 tok`）**：
  - `Arm0_base`（`SUFFIX_MTP=0`）：`steady_tps=132.01 tok/s`（`slot0=60.28 / slot1=69.68, wall=7.742s`）；128-tok `PROFILE_STAGE=3` 拆解：`GPU0 total=18.987 ms (gdn=8.033, moe=4.062, qsa=2.975, ltail=0.353)`、`GPU1 total=17.144 ms (gdn=6.435, moe=3.771, qsa=2.730, lmhead=1.180, ltail=0.318)`。
  - `Arm1_d1a_d128u64_3l`（`GR_U4_ASYM=g128, UP_GROUP=64, 3LAUNCH=1`）：`steady_tps=131.79`（`-0.22`, `PREFIX=[18, 1]`）；2-pass ELF 显示 `imma_gr_down_u4_asym_rN_kernel<128,2>=53V`（仍 >48V 未进 4C），且 `prof` 中 MoE 已省 `-0.662 ms` 但被 `3LAUNCH=1` 额外开销吞掉。
  - `Arm2_d1h_sv2`（`GDN_SPLIT_V_2K=2`）：`steady_tps=132.01`（严格 0-ULP `PREFIX=[511, 511]`），`prof` 实锤 GPU0 `gdn` 降 `-0.450 ms`（`8.033 -> 7.583 ms`），但因 `splitv_2k_k1<2>=113V`（1-CTA/MP）致 GPU1 `gdn` 升 `+0.251 ms`（`6.435 -> 6.686 ms`）；`Arm3_d1h_sv4`（`k1=112V`）：`131.74`（0-ULP）。
  - `Arm4_d1b_u3_edges44`（`U3_EXPERTS=main, KEEP_U4_EDGES=4,4, U3_SPLIT_SH=1`）：成功打包 `17+15` 层 U3（专家显存 `15.6 -> 12.8 GiB`，加载 `43.0 -> 33.72s`），但旧二进制 U3 GU 仍为 `51V`，`steady_tps=121.88`（`PREFIX=[0, 1]`）；`Arm5_d2_hyb6_wo4096_d1b`：`127.05 / 127.86`（`slot1=93.34`）；`Arm5_combo_d2_hyb6`（`GDN_SPLIT_V_2K=2 + ArmD_hyb6_wo4096`）：**`146.04 tok/s`**（`slot0=66.10 / slot1=77.21, wall=6.998s`）。
- **Wave X65 2-pass ELF 破 48V 墙与 6 臂真机实测（远端二进制 `3482b423cbfb23bfac296ecf511673a4`，产物 `/tmp/x65_bench/`）**：
  - **2-pass ELF 审计（`PASS1_EQ_PASS2: True`）**：
    - 方向 1 `imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel` 启用 `DEFER_LOAD=true`（`HERD_MUSA_U3_GU_DEFER_LOAD=1`，默认 OFF fail-closed）全线净降 3 VGPR：`<2,true>` 与 `<4/8/16,false>` 全部 **`51V -> 48V`（压入 `<=48V` 4C）**，`<2,false>` `47V -> 44V`（SMEM=2200, PRIV=0, ATOM=0）；
    - 方向 2 `imma_gr_fpd_r34_down_64cta_kernel`（`HERD_MUSA_GR_FPD_R34=1`，0-shfl 4-pass）：`<U4>` **`V=46, SMEM=2676 B <= 3072 B, PRIV=0, ATOM=0`**（直接 4C），`<U8>` `V=50, SMEM=2676 B`；
    - 方向 2 `gdn_leap` `seqs4/seqs8_dparity_kernel`（`HERD_MUSA_GDN_R34_SNAPS=1`）：`V=53, SMEM=536 B, PRIV=0, ATOM=0`。
  - **真机 6 臂（`split=21, QSA_FP16_KV=1, --lookup 3, 512 tok`）**：
    - `X65_Arm0_base`：**`132.79 tok/s`**（`slot0=60.60 / slot1=70.10, wall=7.696s`，基线零回归）；
    - `X65_Arm1_u3_defer_sh0`（`U3=main, EDGES=4,4, DEFER_LOAD=1, SPLIT_SH=0`）：**`124.66 tok/s`**（较 X64 `Arm4` 121.88 拉回 **`+2.78 tok/s`**、`st1` 提速 `-450 us/beat`，距 U4 仍差 ~350 us/beat）；
    - `X65_Arm2_d2_hyb6_base`（`ArmD_hyb6_wo4096`）：**`138.34 tok/s`**（`slot0=62.91 / slot1=80.03, 359 beats, wait_dr=3.16~3.35 ms`）；
    - `X65_Arm3_d2_fpd_r34`（`+ GR_FPD_R34=1`）：`134.31`（`slot0=61.22 / slot1=88.12, 323 beats`）；
    - `X65_Arm4_d2_gdn_r34`（`+ GDN_R34_SNAPS=1`）：`131.44`（`slot0=60.04` / **`slot1=99.26 tok/s`**, `285 beats` — `slot1` 仅 5.15s 完结 511 tok，后 2.63s 退化为 `slot0` 单槽尾巴拉低 `steady_tps`）；
    - `X65_Arm5_d2_combo`（`+ FPD_R34 + GDN_R34 + SV2`）：`129.45`（`slot0=59.22 / slot1=94.54, 299 beats`）。
- **「缺钢铁人 vs 物理极限」定界**：30 层 Raw-FP16 GDN state（`32 KiB/head`）在 MTT S80 407.75–448 GB/s 下的**纯物理带宽下限仅 `0.281–0.463 ms`**，而 `PROFILE_STAGE=3` 统计的 `gdn=14.47 ms` 实际是整个 `layer_head`（混入 `norm/HC(GR)/qkv_gate/beta_alpha/conv/state/wo`），剩余 ~14 ms 与 `splitv_2k_k1=113V`（缺 MUSA 中途退休栅栏 + `PARK_ARGS`）均属**缺钢铁人**；方向 2 当前 `slot1` 已摸到 `99.26 tok/s`，最大单点工程缺口为全词表 `248320` draft `lm_head`（`wait_dr=3.19~3.35 ms`，频率重排 Compact Draft `lm_head` + `int32` remap 可砍 `~2.0 ms/beat` 且 `main_verify_kl_drift=0`），另有 True-IMMA Teacher-Forced KL（`CMakeLists.txt` + `HERD_ALLOW_IMMA_WITH_DUMP=1`）待远端 `poly_logits_dump` 实测。
- **收尾卫生**：`residual_proc=0, vram_free_mib=[16384, 16384], p2p_free_mib=[14196, 16335], watchdog=active/active, dmesg WARNING 48->48 (delta=0)`。

### 7.29.9 Wave X66：Compact K-row Draft LMHead 实机落地、GDN K1 压入 64V 与 `layer_head` 5 子阶段 X 光拆解（2026-12-20）

- **代码变更与 2-pass ELF 审计（远端二进制 `63c9059ffa131ee45e0922564da6d8df`，产物 `/tmp/x66_bench/`，`OBJ_PASS1_EQ_PASS2: True`）**：
  - **Compact K-row U3 Draft LMHead（`seams.cpp`）**：完成 GPU 侧 K-row U3 draft `lm_head` 打包与全部 **13 处** draft dispatch 接入（`ensure_compact_draft_lmhead` + `musa_draft_lmhead_argmax_dispatch`，严格保留 Option B 完整 `dev_tok_embd`、`main_verify` 零改动，默认 OFF fail-closed）；`imma_u3_argmax_final_kernel`：`20V, SMEM=1556 B, PRIV=0, ATOM=0`。
  - **`GDN_SPLIT_V_2K` K1 压入 `<=64V`（`gdn_leap.hip`）**：在 `raw_fp16_update8_dotq` MUSA 分支补齐 `+R` 中途退休栅栏释放 `ka/qa`，并为 `leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel` 加入 96 B CTA-uniform SMEM `Splitv2kK1ParkArgs`（`static_assert <= 112 B`）。2-pass ELF 实锤 **`<2>: 113V -> 64V (SMEM=2048 B)`、`<4>: 112V -> 62V (SMEM=1664 B)`**，均 `PRIV=0, ATOM=0`，精准进入 2-CTA/MP 档位。
  - **`GR_FPD_R34` 覆盖率拉满 80/80（`imma_repack.hip`）**：去除 `(!do_moe)` 限制，`do_moe==true` 复用 `imma_gr_prep_norm_quant_kernel<true,false,true>` + `imma_gr_fpd_r34_down_64cta_kernel`（`46V U4 / 50V U8, SMEM=2676 B`）+ `finish_up(UPDATE_R=false)`，覆盖率由 41/80 (51.25%) 提升至 **80/80 (100%)**。
  - **`PROFILE_STAGE>=3` `layer_head` 5 子阶段计时（`seams.cpp`）**：零热路径开销拆分 `hc_gr / qkv_proj / conv / gdn_state / wo`。
- **真机 512-tok B=2 实测（`split=21, QSA_FP16_KV=1, --lookup 3, 512 tok`）**：
  - `X66_Arm0_base`：`131.86 tok/s`（`wall=7.751s, slot0=60.21 / slot1=69.60, beat=13.31-13.67ms, wait_dr=1.76-1.79ms`）；
  - `X66_Arm1_d1_sv2_64v`（`GDN_SPLIT_V_2K=2` @ 64V）：`132.01 tok/s`（`+0.15`, `PREFIX=[511, 511]` 严格 0-ULP）；
  - `X66_Arm2_d2_hyb6_base`（`ArmD_hyb6_wo4096`, full 248K）：`125.84 tok/s`（`slot0=57.72 / slot1=96.76, beat=17.89-18.07ms, wait_dr=3.15-3.30ms, acc=69.6/84.7/82.4%`）；
  - `X66_Arm3_d2_compact32k`（`K=32768`，未传 `--counts-json` 退化为原始 ID `0..32767`）：`124.01 tok/s`，**`wait_dr` 实砍 `-0.91 ms`（`3.15-3.30 -> 2.24-2.39 ms`, `-28%`），整拍 `beat` 降至 `16.62-16.91 ms`（`-1.2 ms`）**，但因漏掉后段高频中文/代码 token 致 `acc_pct` 掉至 `49.6/67.6/63.5%`；
  - `X66_Arm4_d2_compact64k`（`K=65536`）：**`131.61 tok/s`**（`+5.77` vs Arm2，`wait_dr=2.41-2.56ms, beat=16.90-17.13ms, acc=58.5/71.3/78.6%`）；
  - `X66_Arm5_d2_compact32k_fpd80`（`+ GR_FPD_R34=1` 80/80）：`122.40 tok/s`（`beat=16.20-17.02ms`）；`X66_Arm6_d2_combo_sv2`：`131.10 tok/s`（`slot0=61.71 / slot1=65.55`）。
- **`PROFILE_STAGE=3` 5 子阶段拆解（`X66_Prof0_base`, `t=2`, 128 tok）**：
  - GPU0 (`lo=0..21`)：`hc_gr=4.941, gdn_state=3.428, wo=1.767, qkv_proj=1.589`（合计 `11.725 ms`），`moe=5.410, qsa=2.788, ltail=0.408`；
  - GPU1 (`lo=21..40`)：`hc_gr=4.322, gdn_state=2.758, wo=2.008, qkv_proj=1.464`（合计 `10.552 ms`），`moe=4.758, qsa=2.794, lmhead=1.242, ltail=0.383`；
  - **30 层 GDN 双卡子阶段排序**：**`hc_gr` (`9.263 ms`, 41.6%) > `gdn_state` (`6.186 ms`, 27.8%) > `wo` (`3.775 ms`, 16.9%) > `qkv_proj` (`3.053 ms`, 13.7%)**；全模型前两大瓶颈实锤为 **`moe` (`10.168 ms`) 与 `hc_gr` (`9.263 ms`)**。
- **「缺钢铁人 vs 物理/边际极限」定界与收尾卫生**：
  - **缺钢铁人**：(1) Compact Draft 32K GPU 引擎已实锤省 `-0.91 ms wait_dr / -1.2 ms beat`，只需将 `0..32767` 替换为通用中英代码词频 Top-32K 即可恢复 `acc_pct` 兑现净提速；(2) `hc_gr` (`9.263 ms`) 与 `moe` (`10.168 ms`) 仍是方向 1 最大杠杆。
  - **物理/边际极限**：(1) `GDN_SPLIT_V_2K=2` 即使压至 `64V` (2-CTA/MP)，在 `t=2` 下仅 `+0.15 tok/s`，两核切分启动与写回开销基本抵消并发红利；(2) `slot0 (60)` vs `slot1 (99.26)` 非调度 bug（`seams.cpp` 对 `idx in {0,1}` 完全对称），系 `doc_288_b` 周期重复退化导致提前 2.63s 完结留出单槽尾跑。
  - **卫生**：`residual_proc=0, vram_free_mib=[16384, 16384], p2p_free_mib=[14196, 16335], dmesg WARNING delta=0`。

### 7.29.10 Wave X67–X68：统一《西游记》评书基准、`256CTA_LPT` 模板隔离回退恢复与 True-IMMA Teacher-Forced KL 根因三层分解（2026-12-20）

- **统一《西游记》评书 512-tok B=2 基准实测（`split=21, QSA_FP16_KV=1, --lookup 3, SUFFIX_MTP=0`，产物 `/tmp/x68_bench/`，备份 `/home/kunweiz/.cache/herd_tmp_bak/x67_x68_bak/`）**：
  - `Xiyou_Arm0_base`（full 248K vocab）：`105.69 tok/s`（`slot0=52.67 / slot1=52.84`, `wait_st1=10.89-11.12 ms`）；
  - `X67V3_Arm3_r1_bi32k_inline_rt`（`bi32k + INLINE_ROUTE=1`）：**`110.47 tok/s`**（`wall=9.251s`, `PREFIX=[511, 511]`）；
  - `X68_Arm1_bi16k_inline_r2preq`（`bi16k + INLINE_ROUTE=1 + ROUTER_R2_PREQ=1`）：`110.36 tok/s`（`wall=9.261s`, `PREFIX=[511, 511]`）；
  - `X68V2`（未模板化 `HERD_MUSA_MOE_256CTA_LPT` 二进制 `aa7afa45`）：`X68V2_Arm0_ctrl` 跌至 `101.79 tok/s`（默认 OFF 回归 **`-8.57 tok/s`**），`X68V2_Arm1_256cta_bi16k` `101.72 tok/s`（`-0.07` vs ctrl，0-ULP 证伪），`X68V2_Arm2_256cta_bi32k` `102.32 tok/s`；
  - **`X68V3_Arm0_bi32k_best`**（`features/grouped-moe/src/imma_u4_experts.hip` 引入编译期模板参数 `bool LPT_2TILE = false` 物理隔离，远端二进制 `30e774d3bc71dbcc64279ed96e5b4cb8`，`bi32k + INLINE_ROUTE=1 + ROUTER_R2_PREQ=1, 256CTA_LPT=0`）：**`110.17 tok/s`**（`wall=9.277s`, `slot0=53.55 / slot1=55.08`, `wait_st1=10.78-11.01 ms`, `wait_dr=1.32-1.37 ms`, `beat=12.54-12.85 ms`, `PREFIX=[511, 511]` 0-ULP，彻底恢复回退）。
- **CMakeLists.txt & Dump-Guard 修复**：
  - `CMakeLists.txt:204-218`：修复 `poly_logits_dump` 在 `HERD_BUILD_TESTS=OFF` 下漏挂 `turboquant-kv yarn-rope leapquant-v3 grouped-moe OPTIONAL` 与 `conversation_file.cpp` 的问题；
  - `features/grouped-moe/src/seams.cpp:3732, 3780`（`!e->opt_.dump` -> `!dump_blocks_imma(e)`）与 `features/turboquant-kv/src/seams_cuda.cpp:1615, 1640`（`try_ph128_sel / try_ph128_dec` 补齐 `&& !e->opt_.dump`）。
- **True-IMMA Teacher-Forced KL Gate 实测与根因三层分解（Xiyou slot0，129 位置，`--tokens @prompt_s0.txt` (101 toks) `--decode @decode_s0_128.txt` (128 toks) `--eval-from 100 --layer-split 21 --top-k 128`，远端 `poly_logits_dump` MD5 `0b9857f9cd81a1ade414b2709aa7f872`，汇总 `/tmp/x68_kl/x68v4_iso_summary.json` 及备份 `/home/kunweiz/.cache/herd_tmp_bak/x67_x68_bak/x68v4_iso_summary.json`）**：
  - **优化开关自门控（`Arm_TrueIMMA_Best` vs `Arm_TrueIMMA_Base`）**：`mean_kl=0.0, p99_kl=0.0, max_kl=0.0, top1=129/129, top5=129/129, max_logp_diff=0.0`（严格 0-ULP PASS）。
  - **对比非 IMMA 原生 FP16 参考（`/tmp/x68_kl/Arm_Ref.jsonl`, `9999/10240 cached`, `19.45 GiB`）**：
    - `Arm_V3_OnlyIMMA`（`--kv fp16`, `grouped-moe` 默认开关）：`mean_kl=1.47406157, p99_kl=6.93119421, max_kl=7.32480903, top1=73/129 (0.565891), top5=108/129 (0.837209)`；
    - `Arm_Iso_NoOutU4`（仅关闭 `HERD_MUSA_IMMA_OUTPUT=0`）：`mean_kl=1.37121851, top1=71/129`（`lm_head` U4 贡献 `+0.103` mean_kl）；
    - `Arm_Iso_RoutedOnly`（关闭 `OUTPUT/U4_DENSE/ALL_U4/SHEXP/ROUTER/HC`，仅保留 routed experts U4）：`mean_kl=0.38003806, p99_kl=1.92738524, max_kl=2.98615423, top1=98/129 (0.75969), top5=124/129 (0.96124)`（默认 `U4_DENSE/ALL_U4/SHEXP/ROUTER/HC` 将高精度 `Q6_K/Q8_0/Q5_K` 降格 U4 贡献最大项 **`+0.991` mean_kl**，top-1 由 `98/129` 跌至 `71/129`）；
    - `Arm_Iso_RoutedOnly_NoGraphs`（`--no-graphs`）：`mean_kl=0.38003806, p99_kl=1.92738524, max_kl=2.98615423, top1=98/129, top5=124/129`（与 Graphs=ON 严格 0-ULP 一致，排除 MUSA Graph bug；且 `OnlyIMMA` 在 `pos=101..115` 预测与 `strata-poly` 逐 token 一致，排除 `poly_logits_dump` harness bug）；
    - `Arm_V3_TrueIMMA_Best`（`--kv q8_0`, `saw4k4v + LEAP=1 + QSA_FP16_KV=1 + INLINE_ROUTE=1 + ROUTER_R2_PREQ=1`）：`mean_kl=1.41509935, p99_kl=6.20906696, max_kl=7.98632214, top1=69/129 (0.534884), top5=109/129 (0.844961)`；
    - `Arm_V3_OnlyQSA`：`mean_kl=0.08008331, top1=117/129 (0.906977), top5=129/129 (1.0)`；`Arm_Iso_OnlyQSA_No5in1`（`HERD_MUSA_QSA_5IN1=0`）：`mean_kl=0.07361522, p99_kl=0.55036001, max_kl=0.98078344, top1=116/129 (0.899225), top5=129/129 (1.0)`（`pos=100/101` 与 Ref 精确对齐）。
- **「缺钢铁人（工程未打穿）」 vs 「物理/本质」定界**：
  - **缺钢铁人（工程未打穿）**：(1) Dense/shexp/router/output 默认 U4 降格带来的 `+1.094` mean_kl（`+0.991` dense/shexp/router/hc + `+0.103` output），可在工程上探索为敏感层/非路由权重提供 U8 IMMA 或原生 `Q6_K/Q8_0` 保真档位，在精度与吞吐间按需重平衡；(2) `QSA_5IN1` 相对 `QSA_5IN1=0` 的微小残差（`0.0801 -> 0.0736`）。
  - **物理/本质**：(1) Routed experts 由非对称 `Q4_K/IQ4_XS`（`19.45 GiB`）二次重量化到对称 Contig64 U4（`15.24 GiB`）固有的 `0.380` mean_kl 量化噪声；(2) `HERD_MUSA_MOE_256CTA_LPT=1` 在 MTT S80 128-SM 上 2-tile LPT 无增益（`-0.07 tok/s`），且非模板化多态分派会劣化默认路径寄存器/指令缓存（`-8.57 tok/s`），必须通过编译期模板 `bool LPT_2TILE = false` 物理隔离。
- **收尾卫生**：远端 `NO_RESIDUAL_PROCS`, `vram_free_mib=[16384, 16384]`；本地 `verify_modules.py` 21/21 PASS、`third_party/upstream` 0 脏行、`NO_URL_LEAK`。

### 7.29.11 Wave X69：图内 `clock64()` X 光审计、DFlash-2 考古退役与 `ROUTER_128CTA=2` 新 SOTA（2026-12-20）

- **图内 `clock64()` X 光拆解（`HERD_MUSA_PROFILE_STAGE=4`，`musa_sym_pp.{hpp,hip}` + `seams.cpp`，`r=2` `split=21` `QSA_FP16_KV=1`，产物 `/tmp/x69_diag/X69_xray_p4_best.err`）**：
  - 扣除探针排空偏差（~`29.6 µs`/probe）后，GPU0（21L，`~11.41 ms`）三巨头占 **83.8%**：**`2×GR ~3.91 ms (34.1%, 9× Roofline)`**、**`MoE ~3.05 ms (26.6%, 2.3× Roofline)`**、**`GDN ~2.64 ms (23.1%, 5× Roofline)`**；`QSA attn ~1.01 ms (8.8%)`、`rt ~0.80 ms (7.0%)`；GPU1 另有 `lm_head ~0.93 ms` 与 MTP `dr ~1.31 ms`。
  - ELF 审计（`/tmp/x69_diag/x69_elf.json`, `x69b_elf.json`）：`imma_u8_router_shgate_128cta_r2_kernel<bf16,false>` **`22–23V, SMEM=2068 B, PRIV=0, ATOM=0`**（满 4-Cluster）。
- **X69-B 7 臂 512-tok《西游记》B=2 实测（`/tmp/x69_diag/x69b_results.json`，全臂严格 0-ULP `PREFIX=[511, 511]`）**：
  - `X69B_Arm0_ctrl`：`110.65 tok/s`（`wall=9.237s`, `slot0=53.82 / slot1=55.32`, `beat=12.45–12.67 ms`）；
  - **`X69B_Arm4_rt128_preq`**（`+ HERD_MUSA_ROUTER_128CTA=2`）：**`111.51 tok/s (+0.86)`** — **新 0-ULP SOTA**（`wall=9.165s`, `slot0=54.23 / slot1=55.75`, `st0=11.64 / st1=10.85 / dr=1.31 ms`, `beat=12.39–12.55 ms`）；
  - 3 项证伪开关已从 `imma_repack.hip` 清理：`GR_DOWN_128CTA=1`（`106.93, -3.72`）、`GR_FUSE_FINISH_0SHFL=1`（`108.79, -1.86`）、`ROUTER_128CTA=1` inline（`108.37, -2.28`）——验证 `mp_21` 128-MP **Anti-Broadcast 铁律**（省掉 2-CTA/8-CTA prequant 微核却向 128 CTA 广播 `>=16 KiB` FP32 穿 SLC 会大幅负收益）。
- **DFlash-2 接受率考古与 6 臂消融（`/tmp/x69_diag/run_df2_arch.py`，`xiyou0`, `B=1`, 128 tok，`--draft-vocab 248320` 全词表零裁剪）**：
  - 英文对照 `S0_b1_doc288`：`72/118 (61.0%, 64.1 tok/s)`；`xiyou0` 基线 `S1`：`20/84 (23.8%, 44.2 tok/s)`；关 FastDF2 切上游 BF16 `F1`：`14/99 (14.1%)`；无损 `G32=1` `F2`：`17/87 (19.5%)`；`STRATA_DCUT=0` `F3`：`19/76 (25.0%)`；**最纯净对照组 `F4`**（关 6 项 True-IMMA U4 降级 + `--kv fp16` + `head=raw_gguf` 417 MB + 上游 BF16 DFlash2）：**`25/102 (24.5%, 16.4 tok/s)`**；**同 `xiyou0` 原生单层 MTP `F6`**：**`36/92 (39.1%, 53.4 tok/s)`**。
  - **「缺钢铁人」vs「物理/本质」定界**：`B=2` 跌至 `11.3%/5.1%` 含 `seams.cpp:23143-23149` 未用 `draft_probs[]` 截断导致分母膨胀（`0.32–0.34 tok/beat`），且 True-IMMA+U3 head 贡献 ~10 pp（`F1 14.1% -> F4 24.5%`）；但清零全部工程误差后天花板仍仅 `24.5%`，远输同模型原生 MTP（`39.1%`），根因系中文评书高熵零重复（`rep3=0.0%`）叠加原版英文主导 DFlash-2 权重与 `Swift-Heretic` 目标分布失配。**用户拍板：DFlash-2 正式报废，全速转冲 MTP 路线**。
- **MTP 词表覆盖与 `wlen=3` 初探（128 tok《西游记》B=2）**：
  - `qwen4_bilingual_32k.bin` 覆盖《西游记》输出 `86.89% / 87.48%`（vs raw prefix 32k 仅 `33.86% / 23.48%`）；`MTP_w2_bi32k` **`110.57 tok/s`**（74 accepted, `wait_dr=1328 µs`）领先 `MTP_w2_full248k` `107.97 tok/s`（75 accepted, `wait_dr=1785 µs`）`+2.60 tok/s`；
  - `MTP_w3_ema_bi32k`（`B2_WLEN3=1, MTP_STEPS=2`）跌至 `100.13 tok/s`（仅 25/128 拍走 `wlen=3`，整拍却涨 `+2.07 ms`：`12.50 -> 14.57 ms`，含图回退/非图开销）。
- **收尾卫生**：远端 `NO_RESIDUAL_PROCS`, `p2p_free_mib=[14196, 16335]`, `dmesg WARNING delta=0`；本地 `verify_modules.py` 21/21 PASS、`third_party/upstream` 0 脏行、`NO_URL_LEAK`。
