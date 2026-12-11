# PolyStrataHerd — Agent Handoff & Operating Rules

本文件是 `/home/kunweiz/PolyStrataHerd` 的权威交接文档与工程约束。接手本仓库的下一任 agent 必须先完整阅读本文件及 `.agent/skills/feature-modules/SKILL.md`。

> **防漂移阅读入口（Open-Closed 零 `sorry` 治理规则）**：
> 本仓库在 `2× MTT S80 (mp_21)` 及多端战役中产生的所有优化思潮与黑话代号（「4 条路子」「6 大黑科技/黑魔法」「CDM + 伪硬同步大核 缝合怪」「PREFETCH 跨矩阵数据流水线」「无自旋末班车」「462→405 核瘦身」「Wave F–L 核弹」等）已统一收口于文末 **[§6. 优化思潮与黑话 Open-Closed 总表](#6-优化思潮与黑话-open-closed-总表2026-12-10-2-mtt-s80--qwen4)**。
> - **OPEN 表** = 所有尚未落地、尚未实测、悬案未查清、**或仅测过失败特例但未穷尽变通法/变种**的条目；严禁遗忘或草率关闭。
> - **CLOSED-DELIVERED 表** = 已集成默认开启并有回归门禁的条目；改动时严禁回退。
> - **CLOSED-FALSIFIED 表（零 `sorry` 铁律）** = **仅允许收录具备显式、无 `sorry`、可追溯至第一性原理（代数恒等式、物理带宽/通信下界、鸽巢/Little's Law、调度偏斜死锁构造或硬件 ISA 指令级包含关系）严格数学证明的窄命题**；且关闭范围严格限定于证明前置假设，**绝不允许用“随便试了一个版本不行”封杀绕开该假设的变通法与变种**。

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

## 6. 优化思潮与黑话 Open-Closed 总表（2026-12-11，2× MTT S80 / Qwen4）

> **准入铁律（零 `sorry` 第一性原理原则）**：
> 1. **任何思潮/方法进入 `CLOSED-FALSIFIED`，必须给出显式、无 `sorry`、可追溯至第一性原理的严格数学证明**（公理/硬件规范 → 显式推导 → 结论 → 严格适用边界）。
> 2. **严禁以“随便试了一个版本跑慢了/报错了”就对整条路线判死刑**。凡未穷尽变通法与变种、或仅在某个受限配置下跑负的条目，**一律不得进入 `CLOSED-FALSIFIED`**，必须留在 **`OPEN` 表**（标记 `[已有失败特例·变种待探]`），如实记录已失败特例及其败因，并显式列出未证伪的变通方向。
> 3. **当前代码基线**：`HEAD` (`6cc3a19`，父基线 `c3cfb6e`) + Wave M1–M10-V 工作区（远端 `2× MTT S80 (mp_21)` `kunweiz@172.24.14.181`，`Qwen4-35B-A3B-UD-IQ2_M-merged.gguf`，推荐生产切层 **`--layer-split 22`**，`HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft`，`HERD_LEAP=1`，`HERD_TQ_KV=saw4k4v --kv q8_0`，`--max-context 4096 --batch 8 --lookup 0 --batch-mtp`）。
> 4. **开箱默认终局成绩（Wave M10-V，0 额外 env，`build/musa-mp21/upstream/strata-poly` md5 `5392927043add99d008472acc496c61b`，`decode.cu.o` 全表 324/324 核 `.private_memory_size == 0` / 活跃 decode 核 `0 B LMEM` & `0 atomic`，双卡 `14196/16335 MiB` 0 泄漏，3 臂 60/60 槽对照 `R0_nodraft_sp22` 金标 100% BIT-EXACT；落盘远端 `~/.cache/herd_tmp_bak/wm10v_{elf_audit,final_default_ab}.json`）**：
>    - **单流（`B=1`）**：NoDraft `51.77–55.19 tok/s`；Pure MTP（2 轮冷启均值）`g1_nl` **`60.39`**（峰值 `60.49`, `+9.42%`）、`g1_doc288a` **`58.56`**（`+8.63%`）、`g1_doc288` **`59.00`**（峰值 `59.11`, `+6.95%`）、`g1_doc1024` **`55.58`**（峰值 `55.67`, `+7.36%`）；
>    - **双流优先目标（`B=2` Tik-Tok + MTP）**：`b2_288` NoDraft **`100.02`** → MTP **`115.68 tok/s`**（Run1 `115.64` / Run2 **`115.72`**，**`+15.66%`**，较 `c3cfb6e` `~90 tok/s` 提升 **`+28.5%`**）；`b2_1280` NoDraft `93.29` → MTP **`106.40 tok/s`**（Run1 `106.31` / Run2 **`106.48`**，**`+14.05%`**）；
>    - **更多流（`B=4 / B=8` Packed Tik-Tok + MTP）**：`b4_mix` NoDraft `133.14` → MTP **`134.03 tok/s`**（Run1 `134.06` / Run2 `133.99`，较 `c3cfb6e` `81.72` 提升 **`+64.0%`**）；`b8_mix` NoDraft `170.29` → MTP **`173.38 tok/s`**（Run1 `173.09` / Run2 **`173.68`**，较 `c3cfb6e` `88.89` 提升 **`+95.1%`**）。

### 6.1 `mp_21`（MTT S80）观测物理量与安全红线

- **硬件参数**：$N_{\text{MP}} = 32$、`L2 = 0`、GDDR6 实测峰值 $\text{BW}_{\text{GDDR}} \approx 407.75\text{ GB/s}$、片上共享高速缓存（SLC）2–3 MB 实测 $499.2\text{ GB/s}$、`clock64()` 固定 `~12.5 MHz` 墙钟、`ASYNC_ENGINE_COUNT = 2`。
- **关键微架构观测与编译器铁律**：
  - 空核 Graph 切核 `2.14–2.15 µs`（4B `END`）；访存核切核 `CsFence + InvCache` 实测耗 `10.5–13.4 µs` 且使跨核重复读 2 MB 从 `4.20 µs (499.2 GB/s)` 跌至 `17.61 µs (119.1 GB/s)`；
  - **三级资源占用悬崖**：
    1. **3 KiB SMEM 4-Cluster 悬崖**：静态 SMEM + ~532 B 元数据必须 **`<= 3,072 B`**；`mp_21` 上 `__shfl_down_sync` 隐式分配 512 B SMEM，**一律改用 `__shfl_xor_sync`**；
    2. **VGPR 占用率悬崖**：256T 核存在 **48-VGPR（4-Cluster）** 与 **64-VGPR（2-Cluster）** 两道悬崖（`65 VGPR` 直接跌至 1-Cluster）；重核若 `__launch_bounds__(256, 4)` 触发 LMEM 溢出，降档为 `(256, 2)` 守住 `0 B` LMEM；
    3. **0 全局原子红线**：计算热核严禁 `atomicAdd`（哪怕在死分支中出现亦诱发 ~3.65× 性能退化）；
  - **ELF `.note` 审计口径与 `mcc` 铁律**：
    1. 审计 LMEM 必须核查 ELF `.note` 字段 **`.private_memory_size`**（**不是** `.local_memory_size`），并同步核查 `.temp_reg_count`、`.shared_memory_size`、`.global_atomic_count`；
    2. `mp_21` 上 `__device__ __noinline__` 函数调用及 `float&` 传址逃逸会引入真实栈帧溢出（实证 `qsa_rope_sincos_noinline` 致 `priv=24`、VGPR `91..94`，改按值返回 `__forceinline__ float2` 后 `priv=0` 且 VGPR 反降为 `67..90`）；
    3. `mcc -O3` NoAlias 下**严禁把同一 `union` 的重叠成员传给 `__restrict__` 形参**（C99 §6.7.3.1 UB，曾致 `U3_main` `fw256_r128` 坍塌为全 `42140`）；
    4. `mtgpu` 内联汇编寄存器约束必须用 **`"+R"`**，严禁使用 `"+r"`；
  - 单层存在 10 段全向量数据依赖（`hc_attn_down → hc_attn_up → qkv → GDN/Attn → wo → hc_ffn_down → hc_ffn_up → Router → MoE_GU → MoE_DOWN`）；
  - 任何跨 CTA 等待必须带 `clock64()` 超时保护；退出销毁必须遵守 **Mystery 2 偏序**（`P2P 清理 → GraphExec 销毁 → 静态缓冲释放 → 置空 P2P-touched e->st_ → ~Engine()`）；带伤必走 `watchdog-hard-reboot`，严禁 `kill -9` 或软重启。

---

### 6.2 OPEN 表（仍开放条目：所有未落地、未实测、悬案未解、或仅有失败特例而变种未证伪的思潮）

> 注：原 **`O-07`、`O-09`、`O-10`、`O-13`、`O-22`** 主线已完整交付并升格至 §6.3（`C-D11 ~ C-D14`），其尚未攻克的特定子变种（`GDN_FUSE_CONV_SEQS4`、`ATTN_XN_CACHE`、`B2_SPLIT_DRAFT`）精确拆留于下表，零遗漏。

| ID | 状态标签 | 黑话 / 思潮代号 | 原始思潮、已有失败特例（若有）与尚未被证伪的变通法 / 变种 | 当前源码锚点 / 缺口 |
|---|---|---|---|---|
| **O-01** | `[未实测]` | **CDM 缝合怪·底层 Graph 节点**（`muGraphAddMem*` / `Conditional`） | `libmusa.so.5.2.0` 真实导出 `muGraphAddMemWaitWriteNode`、`muGraphAddMemAtomicNode`、`muGraphAddConditionalNode`。之前仅查 `CAN_USE_STREAM_MEM_OPS==0` 就跳过，**从未实调 3 个 Graph API** 验证能否走 CDM 硬件流（尤其是 `ConditionalNode` 在 GPU 侧闭环 MTP/循环） | 未写探针 |
| **O-02** | `[未实测]` | **CDM 缝合怪·GPU 写下核参数**（`MUSA_KERNEL_STRUCT_WRITABLE=1`） | 官方 env 说明允许 GPU 核直接修改后续核参数 struct；可实现前核直接改写后核指针/位置/动态分支参数，零 Host 介入 | 未写探针 |
| **O-03** | `[未实测]` | **CDM 缝合怪·剥除冗余 `InvCache` 保 SLC**（`ReadWriteNoBarrier` / `BarrierCommand` / `CmdBuffer`） | 针对跨核 `CsFence + InvCache` 烧 `10.5–13.4 µs` 且掀翻 `499 GB/s` SLC：反汇编/探查 `libmusa.so` 中 `ReadWriteNoBarrier` / `N4Musa14BarrierCommandE` / `N3Hal3M3d9CmdBufferE` 触发条件，查明能否在合法 Graph/HAL 路径中省略非必要 `InvCache`（或证实到底是清 L1 还是清 SLC） | 未反汇编/未实测 |
| **O-04** | `[悬案未查·增失败特例]` | **无自旋末班车（Spin-Free Last-Arriver）+ `__musa_barrier_slc()` 暴亏谜团 & GDN Split-V** | **失败特例**：① 既有 `GDN SPLIT_V=2` 暴亏 `+140 µs/层`、`QSA FUSE_MERGE` 暴亏 `+280 µs/层` 且 `exact=False`；② Wave M10-Q3 零原子 `HERD_MUSA_GDN_VSPLIT_WO=2/4`（`wm10r_verified_ab.json:B2/B3` & `wm10s1:Q3_nd`）实测慢于 `V=0` 且 `0/20` 早分叉（留默认 OFF）。**未证伪部分**：局部轻写同步原语与 `QSA FUSE_MERGE` `exact=False` 根因尚未查清 | `gdn_leap.hip` (`SPLIT_V=0`, `SPLIT_MEGA=0`); `seams_qwen4.cpp` (`GDN_VSPLIT_WO=0`); `attention_overhaul.hip` (`QSA_FUSE_MERGE=0`) |
| **O-05** | `[已有失败特例·变种待探]` | **P0-2：`MoE_DOWN` 局部末班车吞 `moe_combine + r_io`（含解耦对照）** | **失败特例**：① `HERD_MUSA_MOE_DOWN_COMBINE=0` 含 1 global atomic 保持 OFF；② Wave M10-S1 解耦变种 `HERD_MUSA_DECOUPLE_MOE_COMBINE=1`（`wm10s1_verified_ab.json`）在 `B=2/4/8` 全线慢 `-0.82%..-1.47%`（136–544 KB 驻留 499 GB/s SLC，拆分反增 38× `CsFence+InvCache`），已翻回默认 OFF。**未证伪变种**：无全局原子重罚的轻同步原地末班车（关联 O-04） | `imma_u4_experts.hip` (`MOE_DOWN_COMBINE=0`); `imma_repack.hip` (`DECOUPLE_MOE_COMBINE=0`) |
| **O-06** | `[未实现]` | **P1-2：`lm_head` 末班车吞 `argmax_final` + `out_hc_up` 产 CompactX** | ① 3880-CTA `lm_head` 尾端 Last-Arriver 吸收 `argmax_final`；② 在上游仅 64 CTA 的 `out_hc_up` 顺手产出 CompactX（规避了 3880-CTA 重复量化的读/归约放大，见 O-21） | 未实现 |
| **O-08** | `[已实现·opt-in·待压VGPR重测]` | **P1-1：QSA `q4_prep_5in1` 融进 `imma_mixed4` epilogue** | 已实现 5-Role 统一核 `imma_qsa_mixed_prep_rN_kernel`，Wave M10-R4B 修复 64-slot 边界行 63 寄存器直编，Wave M10-V1 改 `__forceinline__ float2` 彻底清零 `priv=24 -> 0`（ELF `wm10v_elf_audit.json`：`<1,true/false>` `75/67 VGPR`、`<2,true/false>` `90/88 VGPR`、`2664 B SMEM`、`0 atom`）。尚未压至 `<=64 VGPR` (2-Cluster) 并在最新基线上重测 A/B | `imma_repack.hip:9483`; `seams.cpp:9578` (`HERD_MUSA_QSA_FUSE_MIXED4_PREP=0`) |
| **O-11** | `[未实现]` | **P1-3 尾项 & 路子 1 剩余零散前导吸收** | GPU0 L1 上游 `q4_ple_gate_norm` + `q4_ple_conv_res` 2→1 核（`ple_key+ple_value` 3→1 已在 C-D09 交付），以及首尾其余零散 norm/quant 前导核的冗余吸收 | 未实现 |
| **O-12** | `[已有失败特例·变种待探]` | **黑科技 5B：`SmoothQuant GR U8→U4`（`smooth_off` 尾表）** | **失败特例**：`wm10r_verified_ab.json:B4_o12_hc_u4_probe`（`HERD_MUSA_IMMA_HC=u4`）实测 `0/18 exact @pos 0` 且陷入 4-token 死循环复读崩坏（MTP 接受率虚高，吞吐数字无效），已保持默认 `u8`。**未证伪变种**：细分组量化 / 离群通道保护 / 核查 `smooth_off` 标定系数或按层混合精度 | `seams.cpp:588` (`HERD_MUSA_IMMA_HC=u8` 默认) |
| **O-14** | `[已有失败特例·变种待探]` | **CDM 缝合怪·确定性驻留 & 无全 Grid 屏障持久核** | **失败特例**：普通 launch `32×512T` 全 Grid 阻塞自旋死锁（见 `CF-01`）。**未证伪变种**：① 实测驱动隐藏参数 `MUSA_EXECUTE_COUNT=1`（驱动定义：`Set the number of blocks dispatched to each core`）能否保证每 MP 确定性驻留 1 block；② **无全 Grid 阻塞屏障的 Work-Stealing / 单向无环任务队列持久核**（不构成循环等待，天然绕开 `CF-01` 前提） | 从未测试 `MUSA_EXECUTE_COUNT` 与 Work-Stealing 持久核 |
| **O-15** | `[已有失败特例·变种待探]` | **CDM 缝合怪·驱动隐藏 env 开关（真实图 & 未测开关）** | **失败特例**：`MUSA_CDM_PREFETCH=1` / `MUSA_GRAPH_USERQ=1` / `BLOCK_ARBITRATION` / `BLOCK_SCHEDULE` 在合成小微基准 `T1..T6` 测得 `1.00×`。**未证伪部分**：① 从未在**真实大模型图**上测；② 未反汇编 `libmusa.so.5.2.0` 证明其在 `mp_21` 是代码级 no-op；③ 未测 `MUSA_BLOCK_DISTRIBUTION_*`、`MUSA_MEMCPY_PATH=5/6`、`MUSA_INFLIGHT_SUBMISSION_LIMIT` | 仅测过合成微基准子集 |
| **O-16** | `[已有失败特例·变种待探]` | **CDM 双队列 / Graph DAG 并发 + 路子 4 单向 Tile 流水（非对称/异构变种）** | **失败特例**：① 同质纯 ALU 双流在 Graph DAG 仅 `1.05×`；② `T5_MOE_1WAY_PIPE` 把 `128+64=192 CTA` 塞爆 32 MP 且打了 192 次 `__musa_barrier_slc()` 输串行。**未证伪变种**：① 总 CTA $\le 32$ 或非对称轻配比（`16+16` / `24+8`）；② 异构重叠（Copy Engine `ASYNC_ENGINE_COUNT=2` ∥ 计算核）；③ 去高频自旋轻握手 | 仅测过 192-CTA 塞爆版与同质 ALU 版 |
| **O-17** | `[已有失败特例·变种待探]` | **核内分工预热 499 GB/s SLC &（若 O-03 通）跨核预热** | **失败特例**：跨核 `T6_COMP_PREFETCH` 因跨核 `CsFence + InvCache` 掀翻 SLC 仅 `1.00×`。**未证伪变种**：① **同一个核内** Warp/CTA 分工预热 2 MB 小矩阵进共享 SLC（不经跨核 `CsFence`）；② 若 O-03 剥除 `InvCache`，重开跨核预热 | 同核内分工预热 SLC 从未实现/实测 |
| **O-18** | `[已有失败特例·变种待探]` | **路子 3 隐藏 ISA 同步/预取指令 & 无 LUT 原生 IQ2/IQ3 代数解码 & 有符号 `__dp4a` ISA 核验** | **失败特例**：① `mcc` 内建名 `__musa_membar_remote_signal` / `__musa_prefetch_only` 编译失败；② naive Gather-Bcast `62–80 µs`；③ SMEM LUT 解码 IQ2/IQ3 32-bank 冲突仅 35–99 GB/s；④ signed `__dp4a` 慢 `3.20×`。**未证伪变种**：① 反汇编 `mp_21` 官方库确认 ISA 原生指令；② 无 SMEM 冲突的代数/寄存器 `prmt`/Constant-Cache 原生 IQ2_S 解码 | 未做 ISA 深度反汇编与无 LUT 代数 IQ2 解码 |
| **O-19** | `[已有失败特例·变种待探]` | **PREFETCH 深预取（3-deep / 4-deep 在不跨 48-VGPR 档前提下）** | **失败特例**：512T 核硬加 4×`uint4` 4-deep 跨过 VGPR 悬崖从 `358.2` 跌至 `202.5 GB/s`。**未证伪变种**：按 occupancy-MLP 约束在轻循环体（128T/CTA 或 `uint2` 窄预取，总 VGPR $\le 48$）上验证 3/4-deep | 仅测过 512T 超寄存器 4-deep 版 |
| **O-20** | `[已有失败特例·变种待探]` | **路子 2A/2B & 黑科技 3 的高并发（$G \ge 64$）负载均衡融合与 CTA 粒度变种** | **失败特例**：① 旧版 32-CTA `GDN_MEGA` / `MOE_MICRO_MEGA` / 18-CTA `MOE_ZERO_BAR` / 32-CTA `ROUTER_SHGU`；② Wave M10-P `MOE_DEDUP_INLINE_ROUTE=1`（`wm10p_probe_ab.json:A3` 慢 `-3%..-7%`）；③ Wave M10-S3 `MOE_DEDUP_DOWN_R64=1`（`wm10s3_verified_ab.json` 8/8 慢 `-0.79%..-2.08%`，`L2=0` 下 2× `h_buf` 读与 2× 量化放大超 0.5 波收益）；④ Wave M10-Q1 `GR_PACK_INJ`（`wm10pq12` 亏 `-3.4..-3.7 tok/s` 已撤）；⑤ Wave M10-S4A `GDN_MIXED2_GROUP=2/3`（91–110 VGPR 掉档输 `G=1` 58 VGPR）。**未证伪变种**：保持 `r128` 16 CTA/专家不放大激活读的前提下压低 `subr2` VGPR 至 `<=64`；压低 `gr_fused_norm_down<*,true>`（67/68 VGPR）与 `moe_combine_norm_down`（77/82 VGPR）至 `<=64`；高并发均衡 `ROUTER_SHGU` | 旧版均保留 opt-in (`=0`)；不放大激活读的低 VGPR 变种待探 |
| **O-21** | `[已有失败特例·变种待探]` | **量化 / 图融合 / 批调度未尽微变种（含原 O-07/O-13/O-22 剩余子项）** | **失败特例**：① `U3_EXPERTS=main`（M10-M3 根治 NoAlias UB 后 `wm10_qg1_sprint.json` 仍因占用率/切层慢于 U4 ~5–6%，留 opt-in）；② `DRAFT_BLK40_U4=1`（`wm10p:A4` `b2_288` 跌至 `99.71` 且接受率降）；③ `B2_WLEN3=1`（`wm10_qg1` `b2` 掉 20–31%）；④ `GDN_FUSE_CONV_SEQS4=1`（原 O-07 多序列子项：`wm10s2s4` `b4` 0/4 错，留 `=0` 待查 `seqs4` 状态索引）；⑤ `QSA_SHARED_KV2=1/2`（111 VGPR 1-Cluster，`wm10tu:Arm2` 证 `=0` 在 `b2_288/1280` 快 `+0.29/+0.32`）；⑥ `WO_R4_SK4=1`（`wm10tu:Arm6` `b8` 略负+diff 留 `=0`）；⑦ `U3_WQKV` / `QSA_QR_SMEM` / `U3_LMHEAD_INLINE_QUANT`；⑧ `HERD_MUSA_ATTN_XN_CACHE=0`（原 O-13 子项，待 `B=4/8` 重测）与 `HERD_MUSA_B2_SPLIT_DRAFT=0`（原 O-22 `B=2` 草稿子项）。**未证伪变种**：修好 `GDN_FUSE_CONV_SEQS4` 精度后重测 `B=4/8`；将 `ov_saw_skinny_window2_hot` 压至 `<=64 VGPR` 后重测超长上下文；`B=4/8` 复测 `ATTN_XN_CACHE=1`；查清极低频跨请求顺序敏感点（`S3_off`/`Arm5/Arm6` `b8 s7` 偶发 1-ULP diff） | 全部保持默认 `=0`（opt-in） |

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

### 6.5 下一步推荐执行顺序（持续消耗剩余 OPEN 表，零 `sorry` 推进）

1. **优先冲刺单核 2-Cluster 占用率（`O-08` + `O-20` 低 VGPR 变种，零风险高 ROI）**：
   - 将已清零 LMEM 的 `imma_qsa_mixed_prep_rN_kernel`（`75/67/90/88 VGPR`）、`gr_fused_norm_down<*,true>`（`67/68 VGPR`）与 `gr_fused_moe_combine_norm_down`（`77/82 VGPR`）在不增加激活重读（严守 `r128` 16 CTA/专家）的前提下压进 `<=64 VGPR` 2-Cluster，并重测 `HERD_MUSA_QSA_FUSE_MIXED4_PREP=1` A/B。
2. **修复并重测两大已落地 opt-in 潜力点（`O-21`）**：
   - 排查 `HERD_MUSA_GDN_FUSE_CONV_SEQS4=1`（`b4` 0/4 错根因，打通 `B=4/8` 30 层 GDN O-07 融合）；
   - 将 `ov_saw_skinny_window2_hot` 从 `111 VGPR` 压至 `<=64 VGPR` 后重测长上下文 `B=2/4/8`；在 `B=4/8` 重测 `HERD_MUSA_ATTN_XN_CACHE=1`。
3. **30 秒真机底层探针一次性裁决 CDM 悬案（`O-01` + `O-02` + `O-03` + `O-04` + `O-14/15`）**：
   - 实调 `muGraphAddMemWaitWriteNode/MemAtomic/Conditional`、`MUSA_KERNEL_STRUCT_WRITABLE=1`、`MUSA_EXECUTE_COUNT=1`、`ReadWriteNoBarrier` 探查与 `__musa_barrier_slc()` 脏 SLC 代价；若局部无原子轻同步打穿，立刻收割 **`O-05`（P0-2）** 与 **`O-06`（P1-2）**。
4. **原生 IQ2_S 代数解码探索（`O-18`）**：探索无 SMEM LUT bank 冲突的寄存器 `prmt` / Constant-Cache 原生 2.56-bit 解码，突破 U4 4-bit 理论 DRAM 带宽下限。
