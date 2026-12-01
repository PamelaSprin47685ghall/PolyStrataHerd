# PolyStrataHerd：Sage A1.5 单卡长上下文推理系统设计

**设计版本：1.0 · 2026-11-29 · 供实施评审，不是已部署软件**

目标机器：AMD Radeon RX 6800 / Navi21 / gfx1030 / 16 GiB；模型：SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf；引擎：PolyStrataHerd。确定的算法：SAW-INT4、BFLA V2、HachiWare、LeapQuant V3。实现语言：C++17、HIP、少量 Python 验证工具。上游保持只读。

本文件以仓库 `PamelaSprin47685ghall/PolyStrataHerd` 的 `main` 提交 `f9a45be7bacf96af4e161d9459d9ada2050be205` 为事实基点。子模块基线为 `simplexai-labs/PolyStrata@d62dfacbe185dfbb447e79c5fb1091ae189afc64`。本文没有执行真机推理，没有修改或提交仓库，没有下载整个 GGUF。所列源码位置来自 GitHub 读取的固定版本与仓库交接记录；构建、测试、显存峰值和性能的新增指标均是设计、计算或待执行验收，绝非实测。文末附有独立 CPU 参考验证的结果与脚本（不等价于论文官方实现或 HIP 验收）。

## 阅读与实施导航

- 第 1–4 章：裁决、现状、内存与性能模型、模块拓扑；先读完再写代码。
- 第 5–8 章：四项算法的数学、设备端执行和明确的非目标。
- 第 9–13 章：真实上游调用、跨模块生命周期、快照与回滚、显存调度、HIP 工程。
- 第 14–18 章：配置、测试、实施任务、故障与发布验收。
- 附录 A–F：参数化容量模型、HachiWare 预算搜索、BFLA 工作量、LeapQuant 状态预算、组合及边界测试登记册。每行是不同的可计算输入或不同的待执行试验，不是已取得的性能结果。
- 附录 G：可执行的小型数学 oracle、运行记录和来源索引。正文及附录合并为一份可版本控制的 Markdown。

约定：`[R]` 表示仓库已有的记录或源码可见事实；`[P]` 表示论文原方法；`[D]` 表示本设计的选择；`[C]` 表示由明示参数算出的值；`[T]` 表示尚需实验验证；`[X]` 表示已知不兼容或明确不纳入此交付。不能把 `[C]` 的字节数叫作显存实测，不能把 `[P]` 的异平台成绩叫作本机收益，不能把 `[D]` 的名字当成已经存在的接口。源码符号和拟新增接口分别标明。

---

## 1. 裁决：在这台卡上优化什么

### 1.1 目标不是把四篇论文装进同一个进程

RX 6800 上运行 35B A3B MoE 混合模型，最大的工程价值是让已经足够强的权重量化版本保持质量和驻留，在超长上下文中依然完成任务。模型已经按结构分配权重精度，不再开展权重改量化、专家训练、模型裁剪。四种新方法只处理推理期间生成的状态。它们不能相互替换，也不能把各自的最高加速倍数相乘。真实目标分成三个可独立否决的条件：

1. **可用性**：不损坏原有 API、前缀恢复、长生成、两路并发和回滚语义；零补丁仍可运行同一模型。
2. **质量**：相对于同一 GGUF 的原生 Q8_0/FP32 基线，保留长推理、事实召回、跨轮编辑和代码任务。低精度、稀疏、低秩、淘汰分别归因；出现无限复读即拒绝发布，不以首 8 token 相同掩盖后段退化。
3. **资源**：减少真实峰值 VRAM、专家搬运和长上下文 TTFT/TPOT；保持短任务与真实并发的服务质量。16 GiB 是物理约束，配置 `--max-context` 不是已经获得该长度的证据。

此前的选择是确定的：HachiWare、BFLA V2、LeapQuant、SAW-INT4。此处不重新比拼其他论文。决定如何实现属于本设计；具体 rank、预算、窗口、旋转阶数、并发长度需要实验，而不是替用户把所有实验开关预先锁成生产常量。

### 1.2 必须先说清楚的五个冲突

**SAW-INT4 不一定更省。** 现在的生产候选是 Turbo4K3V，464 B/层/token，而按每物理 KV head 一个 FP16 scale 的对称 INT4 K/V 布局需要 520 B。SAW 比原生 Q8_0 小约一半，却比当前 Turbo 更大。选择 SAW 的理由是提高质量下限、简化解码（线性整数码而不是 3-bit 码本），并给后续 HachiWare 提供统一行格式。不得报告它比 Turbo 又省一半。

**HachiWare 不能消除首次 prefill 的全部缓存。** 论文先完成 prompt 的状态生成，再压缩特选的 K/V。压缩前的原始数据、稠密历史、SVD workspace 和新表示可能短时间并存。若只证明最终 500 MiB，仍可能在第 90% prompt OOM。需要分相位的资源策略与可验证的 host 暂存方案。

**BFLA 的稀疏列表不等于 HachiWare 的淘汰列表。** 前者是当前 query tile 的临时计算支持集；后者是下一轮还能访问哪些历史状态的持久策略。把临时未选中 token 删除会让新 query 的答案消失，属于语义错误。BFLA 必须拥有自己的 index 但不能拥有历史删除权。

**LeapQuant 不只是将 `float*` 改成 `int8_t*`。** 上游 `state_` 既承载递归矩阵与卷积历史，也被 `seq_state`、快照、回滚、checkpoint 指针差值使用。只替换 GDN kernel 而保留全量 FP32 读写不会得到论文的资源收益；直接改指针类型又会破坏外层 ABI。必须先完成语义，再争取去掉镜像。

**四模块共享同一上游函数时不能各装一个替换。** 仓库已有 11 个 Turbo seam。新增算法不能分别接管同一个 `alloc_caches` 或 `attn_store`。装钩顺序不是数据协议。选择一个唯一的 Softmax 生命周期适配层，下面用显式端口组合三个独立算法；GDN 有自己的端口。核心 registry 不引入模型知识，历史模块不偷偷穿透到新布局。

### 1.3 非目标与硬边界

不改 `third_party/upstream` 中任何文件，不更新 submodule 指针，不引入 CUDA/Blackwell 专属矩阵指令，不改权重、tokenizer、专家路由和采样语义，不恢复不存在的 MTP 张量，不把 DFlash2 重新作为默认。暂不支持新模型架构、跨 GPU、图像、Clover 非因果猜测块、所有低精度和环缓存任意组合。对于初期尚不支持的调用，拒绝选择该配置或走一个**事先声明且可观察、与当前表示一致**的完整支持路径；不能在运行中把 INT4 指针误作 Q8 指针交给原函数。

将所有功能作为可以关闭的模块交付。没有充分证据时宁可维持现行生产档。实现完成的定义是可用的服务，不是几份 `.hip` 编译通过。仅有研究分支可以接受清楚标出的限制；切换 `scripts/serve-sage-a1p5.sh` 默认值之前，必须通过生产档验收。

## 2. 事实基线：仓库、模型与机器

### 2.1 固定版本与可信事实的优先级

读取的仓库树包含 `features/core`、`turboquant-kv`、`dflash2`、`yarn-rope`、`stable-checkpoint`、`resident-trim` 和工具目录。主入口是构建系统挂载的上游 `strata-poly`。当前 `README.md` 的几处历史描述比最新脚本旧；以实际固定提交中的 CMake、源码、JSON、shell 脚本及对应版本实测记录为准，历史结论只用于建立回归门。不用 README 的一句话覆盖具体实现。

| 事实 | 固定来源 | 工程意义 |
|---|---|---|
| 根仓库固定 `f9a45be7...` | GitHub main/树 | 后续所有符号、代码审查与基线复现以提交为单位 |
| 上游 `d62dfacbe...` | AGENTS.md §1、.gitmodules | 只读 overlay；不能直接修上游 `Qwen35` |
| `features/core` 无上游头文件依赖 | .agent/skills/feature-modules/SKILL.md | 不能把算法 registry 塞进 core 作为特例 |
| `configs/strata-sage-a1p5.json` 当前 `--max-context 524288` | 实际 JSON | 512K 不是训练窗口；与 AGENTS 中较旧 262144 记录区分 |
| launcher 默认 `turboquant-kv,yarn-rope`，并尝试附加已编译的 stable-checkpoint/resident-trim | scripts/serve-sage-a1p5.sh | `HERD_MODULES` 显式值优先；实验必须冻结完整模块列表 |
| `HERD_TQ_KV=turbo4k3v`、`HERD_YARN_FACTOR=2.0` 是 launcher 默认 | 同上 | 不可将默认服务当原生 Q8/原生 RoPE 对照 |
| `--batch 2` | 配置、上游 engine.hpp | Options::batch 是附加序列容量，不简单等于只有两份状态；实际 BGEN 并发与已分配槽数都要记 |
| `--vram-reserve-mib 512 --expert-gpu-reserve-mib 0` | 当前 JSON、AGENTS 历史 | 专家调度已有显著优化；勿擅自放大 reserve 或取消动态回收 |
| 3 种 KV row 宽：1088/744/464 B/Full Attn 层 | turboquant README、AGENTS、seams.cpp | 原布局互斥，旧 checkpoint 不能透明解释为新布局 |
| 模型 GGUF 大小 14,841,232,768 B | AGENTS §2 | 文件长约 13.822 GiB，不是实测分配量或强制全量驻留字节 |
| 733 张量，Q8_0 311，F32 301，IQ3_XXS 75，IQ3_S 26，Q2_K 15，IQ2_S 2，IQ2_XS 2，Q5_K 1 | AGENTS §2 | 混合权重已支持的仓库记录；不要把所有权重重新按 4 bit 估计 |
| 0 MTP 张量 | AGENTS §2 | 保留 native suffix lookup，不能声称 native MTP 加速 |
| 当前模型 40 层，30 GDN/10 Full | AGENTS、固定架构 | 20 个物理 KV head，而非 160 个 Q head |
| 128K/256K 满载等长测量有缺项 | D12-STATUS.md、MEASUREMENTS.md | 不把单短测推广到 512K |

模型卡链接：https://huggingface.co/Heitor0408/SAGE-A1P5-DERISKED-GSQ-RCO-GGUF 。本轮该页面直接读取失败，具体文件名与字节数取自仓库 `AGENTS.md`，不是重新校验下载物。P0 需把 GGUF 完整 SHA-256、文件大小、`--inspect` 或相应元数据输出与实际 tokenizer hash 归档。不可仅用文件名确认模型。模型许可及仓库各组件许可需在实现/发布时确认。

### 2.2 模型几何与矩阵约定

| 参数 | 值 | 用途 |
|---|---:|---|
| 层数 L | 40 | 真实层 id 从 GGUF block 识别，不按固定模数猜 |
| Full Attention 层 L_A | 10 | KV 长度随上下文增长 |
| GDN 层 L_G | 30 | 递归状态每序列固定 |
| Q heads H_Q | 16 | 每层 16 个 query 输出 |
| KV heads H_KV | 2 | 每层两个物理 K/V head |
| GQA group | 8 | Q head 到 KV head 的映射需与实际 kernel 一致 |
| d | 256 | 每个 Full Attention head 维度 |
| RoPE n_rot | 64 | 仅旋转规定的 64 个维度，分轴/布局服从上游 |
| rope.freq_base | 1e7 | 位置编码参数 |
| orig_ctx | 262144 | 原训练上下文 |
| GDN value heads | 32 | 每层 32 个递归矩阵 |
| GDN state dimension | 128 × 128 | FP32 递归矩阵，不含卷积 |
| experts/layer | 256 | 路由专家总数 40×256=10240 |
| active routed+shared | 8+1 | 不改变路由 |
| vocab | 248320 | logits oracle 必须全词表对齐 |

`conv_dim = 2*k_heads*s_dim + d_inner`，`d_inner=v_heads*s_dim`，卷积历史为 `3*conv_dim` float/层。`k_heads` 在当前交接摘录未给出实值，不应凭 63 MiB 推回并冒充配置；附录以 `k_heads=16` 的示例进行卷积预算（若实际不同，重算），纯递归矩阵 60 MiB 是由已知参数精确算出。读入 GGUF 后生成一次 `ModelGeometry`，包含层序、Q→KV 映射、GDN 头映射和 RoPE 轴布局；各模块不再独立解析同一个 metadata key。

内存中的抽象张量按 token、物理 KV head、channel 排列；实际上游有 `k_codes` 和 `k_scales` 分离、可能有不同 strides，设计接口通过显式 stride 描述，不要求磁盘布局与 GPU layout 相同。K 有四种互斥 domain：raw projection、归一化但未 RoPE、归一化后已 RoPE、已 RoPE 后的 Hadamard 域。Q 同样明确 domain。V 没有 RoPE，但可能处于旋转域。每个 view 必须携带 domain 和 row format，不能仅传 `float*` 和维度。

### 2.3 RDNA2 限制与已验证运行环境

仓库 AGENTS 记录本机 CPU 为 Xeon E5-2603（4 核 1.80 GHz），ROCm 安装 `/opt/rocm/core-10.2`，另有 7.2.4，GPU `gfx1030`、VRAM 约 15.99 GiB、理论带宽 512 GB/s、wave32、无 MFMA/WMMA。软件版本记录为 HIP 7.17、AMD clang 24、CMake 4.2.3、Ninja 1.13.2、GCC 15.2.0、Python 3.14.4；以上是仓库报告，并非本次读取机器获得，部署前以 `hipGetDeviceProperties`、编译器与驱动报告确认。不得从它们推断可用 FP8/FP4 tensor core。

`/dev/kfd` 和 render node 的访问权限在仓库已遇到过，运行必须使用有设备授权的用户，不改变系统权限以绕过失败。构建时明确 `-DCMAKE_HIP_ARCHITECTURES=gfx1030`；日常 `STRATA_BUILD_TESTS=OFF`，只编 Herd 测试。原生引擎行协议不是 HTTP 服务，`server.py` 是实际 HTTP adapter，`BGEN` 才是两条请求的真实并行；两条 `GEN` 是串行对照。需要在日志中分开 engine READY 与 HTTP health READY，首次加载的历史 152–155 s 不误判成推理 hang。所有新 bench 采用独占卡、无其他 GPU benchmark、真实 tokenizer prompts，不自动停止他人的进程。

### 2.4 已有模块的去留

| 模块 | 决定 | 原因与需要保留的证据 |
|---|---|---|
| core | 保留 | ELF descriptor、selector、registry、唯一 installer、fail-closed |
| turboquant-kv | 兼容过渡保留；新档与其互斥，验收后退役 | 已有实测、可回退。保留现有 fixture 和历史测量；不允许 SAW 与 Turbo 同时写同一 cache |
| yarn-rope | 保留，默认档分开验证 | 已有 factor 2.0 配置；pre/post-RoPE、序列位置、持久缓存 identity 必须一致 |
| stable-checkpoint | 保留，重新验证 | 仓库针对约 63 MiB host state buffer 的 `munmap` 阻塞做窄作用域池；新快照尺寸可能跨阈值 |
| resident-trim | 保留，不扩大作用域 | 已测 `MADV_DONTNEED` 在密集请求下导致 TTFT 阻塞；保留内存压力退出条件 |
| dflash2 | 非默认；初期明确不兼容新缓存 | 历史实测净损失，复杂回滚契约；不把它当新的性能杠杆 |
| native suffix lookup | 保留目标语义 | 真实长生成、accept/reject 都进入测试；不得因跑分方便永久禁用 |

`stable-checkpoint` 的池是 host 生命周期优化，不应由 LeapQuant 偷偷接管分配器。`resident-trim` 的保留策略必须看真实 host memory 压力，不为 GPU cache 腾空间而取消原有 RAM guard。对两者的变化仅从它们公开的行为和回归测试验证。

### 2.5 历史实测：能使用和不能使用的数字

AGENTS 的历史 262K 配置下 Turbo4K3V 与 Turbo3V 的 9-row teacher-forced mean KL 分别为 0.00302/0.00215，max 0.01017/0.00674，top-1 9/9；512 单流约 79.34/81.14 tok/s、真双流约 73.55/75.93 tok/s。短序列日志不能证明 262K 满载。`D12-STATUS.md` 的 65K Q8 K+Turbo3 V fused 单流报告 46.98 vs 37.77 tok/s、prefill 805.73 vs 657.85 tok/s；当前 fused 门受布局与 batch 限制，不能当 Turbo4K3V 双流的成绩。记录中放宽 batch fast-path 导致 stdout 提前关闭、未明原因，已回滚；新模块必须重做该边界。旧标量 Turbo 满载超时不是新构建的证据。旧原生 Q8 `262136+8` 完成约 1204.6 s prefill，发生在不同 reserve/配置，不可与未来新档直接比倍数。

仓库也明确否定过一个假设：节省 225 MiB 不意味着启动时增加约 195 个专家槽；lazy cache 与动态显存使实测只增 8 槽。现在 10240/10240 的全驻留已经有历史记录；新系统要证明在**持续使用**最大上下文时的专家驻留及重载次数，而非只看 READY 的槽数。评估必须同时报告 peak VRAM、实际 KV allocated/resident、expert cache hit/bytes、free/reserved 和并发时每槽上下文长度。

## 3. 容量、带宽和计算的统一账本

### 3.1 量纲和预算函数

统一使用 byte，展示时 MiB=2^20、GiB=2^30；512 GB/s 是十进制带宽，不等于 512 GiB/s。令 `T` 是已经承诺的 token 数，`S` 是真实有状态序列数（不是 CLI batch 字面值），`C` 是每层每 token 的有效 row bytes；物理缓存的 payload 为 `L_A*T*C`。实际还包括 page rounding、表、allocator 映射粒度、状态、图、临时张量、驱动、显示、外部占用。`C` 不乘 Query head 数。

`M_total = W_res + M_context + M_gdn + M_snap + M_graph + M_scratch + M_capture + M_factor_workspace + M_io + M_driver + M_other`。

不重复计数：W_res 是实测真正驻留权重/专家，不等于完整文件长度；图中引用而不分配的 pointer 不再次计 bytes；压缩过程中未释放的旧页属于 capture/旧 context；host pinned RAM 独立计账（另有显存映射、不可随意 page-out）。每个阶段做 `max_t(M_total(t))`，而不是把每项独立最大值误加当实际峰，也不能只取结束状态。为了给新布局可行性做早期筛选，附录采用保守假设：14,841,232,768 B 当权重参考上限、0.5/0.75/1 GiB 等其他 overhead budget（其中涵盖图与 reserve 的一部分，由运行时实测替换），另单列 GDN state。这个计算可检出明显不可能的全驻留场景，不是 capacity planner 的承诺。

### 3.2 原生、Turbo 与 SAW 的行宽

每 Full 层两份 K/V × 两个物理 head × 256 channels。FP16 每层 token 2048 B；Q8_0 每向量 256 code bytes + 8×2 scale bytes，合计每层 1088 B。Turbo3 V + Q8 K = 744 B；Turbo4 K+Turbo3 V = 464 B。SAW 设计候选 A 每向量 128 packed bytes + 一个 FP16 scale = 130 B，每层四向量 520 B；候选 B FP32 scale 528 B。另可测试每 64 channels FP16 scale（544 B）与每 32 channels（576 B），这是本机 layout 变体，不冒充原论文默认。

| 每序列上下文 | FP16 | 原生 Q8_0 | Turbo3V | Turbo4K3V | SAW 520 B | SAW 相对 Turbo4K3V 增量 |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 160 MiB | 85 MiB | 58.125 MiB | 36.25 MiB | 40.625 MiB | 4.375 MiB |
| 65536 | 1280 MiB | 680 MiB | 465 MiB | 290 MiB | 325 MiB | 35 MiB |
| 131072 | 2560 MiB | 1360 MiB | 930 MiB | 580 MiB | 650 MiB | 70 MiB |
| 262144 | 5120 MiB | 2720 MiB | 1860 MiB | 1160 MiB | 1300 MiB | 140 MiB |
| 524288 | 10240 MiB | 5440 MiB | 3720 MiB | 2320 MiB | 2600 MiB | 280 MiB |

`2600 MiB + 13.822 GiB` 已超过 16 GiB 的粗略参考和，还未计 state/scratch/driver。因此 512K SAW-only 全权重全缓存单卡没有理论保证；选择 host 或专家弹性，或者 HachiWare。两路 512K 的状态更不应默认接受。256K SAW-only 还需真实峰值验收；仅“量化后小于 2 GiB”不够。

GPU 带宽的简单上界：假设 decode 每步所有 KV 数据读一次，单独 Full Attention 的理想时间约为 `B_read/512e9` 秒。如果 256K FP16 全读是 5 GiB，约 10.49 ms；SAW payload 1.2695 GiB，约 2.66 ms。若 GQA 8 个 query head 不复用，读次数会增大；L2 命中又会减少 DRAM 字节；解包、缩放、归约、kernel launch、专家与 GDN 时间不在公式内。此处计算只作为带宽下界/瓶颈判断，不是 TPOT 预测。以实际 profiler 的 DRAM traffic（若设备/工具支持）和每层 event 时间替代简单上界。

### 3.3 HachiWare 的真实成本

选择 `M` 个物理 SCB head（0≤M≤20；正式启用要求 M≥1）、`rK,rV` 低秩、`d=256`，独立 K 和 V 因子半精度。对 N 个可重建历史 token，因子字节 `2*(rK+rV)*(N+M*d)`。若保存 rank 标量/均值也必须计入；本设计第一版 `B=ΣVᵀ` 将奇异值吸收，不中心化，若中心化额外存每 head mean 并还原。K 和 V 的 rank 独立，不得将两个 `A` 误当共享一个。

EB head 数 `E=20-M`。每 head 持久保留 `min(N,κ_E)` 个历史 token，表示为 K,V 行对 `2*(128+2)=260 B` 或高精度；加每个 token 的原始 uint32 position（4 B），不是 layer row 的 520 B。Anchor 的 post-RoPE K 独立存储：M_a=1/2 个物理 head，Q8_0 272 B/token/head 或 FP16 512 B/token/head；可研究从 A、B 分块重建，但这是显式算力/带宽权衡，不应假装免费。Active SCB materialized K/V 为 `M*κ_A*2*d*bytes_per_scalar`，例如 FP16 1024 B/head/token，至少还有 position 表。若保留双 bank，为 2 倍 active payload；再加 late tail，generation buffer、sink/recent、selector scratch、压缩临时和页开销。Anchor row 的 token 顺序与完整历史一致，不随 active bank 排列而变。

例：T=262144，M=8，rK=128，rV=192，κ_A=4096，κ_E=4096，anchor=1 个 Q8_0；忽略尾和 metadata，rank 数据约 161.25 MiB，EB SAW 数据约 12.19 MiB，anchor 68 MiB，FP16 active SCB 单 bank 32 MiB。双 bank 64 MiB。合计约 305–306 MiB（后续附录明确加 position、tail、selector scratch），相比 SAW-only 1300 MiB 有相当空间。然而这不是质量已验证的配置，rank 128/192 可能对 Sage 太小，anchor 使用 Q8 也不同于部分论文设置。若 rank 总和扩大到 1024，factor alone 接近 516 MiB；512K 会将 token 因子和 anchor 部分加倍。要看 rank 的实际谱、重建误差与长程评测。质量不足时提升 rank、active 预算或减少 EB，不能为了容量硬裁剪。

关键峰值：若收集 N=524288、M=8 的归一化 pre-RoPE K 与 V 的 FP16 原始样本，约 4 GiB（`N*M*d*2*2`）。甚至在 SAW 历史满驻留之前已经太大；不能在 GPU 上简单 concat 后调完整 SVD。SVD 的工作集和数据读取是工程主战场。至少有两个模式：论文式全 prompt one-shot（允许有界 host spool/分阶段迁移，保持一次整体 factorization）与显式标记的 segmented 变体（每 sealed segment 独立因子）；后者不能继承论文指标，跨段 active 排名与校准要重新测。P3 优先短/中上下文完整算法，512K 准入依赖实际资源求解，不预支收益。

### 3.4 LeapQuant 的状态字节与回滚乘数

每个 GDN 层有 32×128×128=524288 个 state scalar，30 层共 15,728,640。FP32 精确矩阵 payload 62,914,560 B=60 MiB/序列，FP16 30 MiB，INT8 裸 residual 15 MiB。卷积历史（约几 MiB，依 `conv_dim`）、scale、compensator 和 buffered updates 额外计入。FP32 snapshots 如果有多个，按实际同时活跃快照数乘，不可只报告 15 MiB residual；上游 `snap_`、`step_snap_`、host checkpoint、prefix marks 可能多份。`--batch 2` 的 engine `sequences()` 包含 bound slot 与其他 slots，所以容量模型要分别覆盖 1/2/3 份，不凭用户请求数推断预留份数。

LeapQuant 的窗口 W，补偿秩 c。以每个 state head 的 residual row scale 与 smoothing scale 各 FP16×128、补偿向量 FP16×(128+128)×c、journal FP16 K/U 与 FP32 scalar α 为一个候选，带宽与容量见附录 E。若 journal 改 FP32，按参数重算。连续历史更新保留 W-1 个 tuple，准备窗口 commit 时需要 bounded scratch 或分 head materialization。第一版 canonical FP32 mirror + quantized shadow 会**增加**内存；它用于数学对照，不得作为压缩上线。第二版只缩减热路径读写，若仍保留 full mirror、旧 snapshots，则只可宣称经实测的带宽收益。第三版只有在新的生命周期 owner 能恢复精确 representation 时才释放旧 resident state。

### 3.5 分离的时间模型

`TTFT = T_admit + T_restore + T_expert_prepare + T_prefill_nonattn + T_prefill_attn + T_index + T_factorize + T_initial_refresh + T_sample + T_protocol`。HachiWare 的 one-shot factorization 在首次输出之前完成才算 TTFT 内，若懒构建，则其余耗时计第一段 TPOT/端到端，不能挪出账本。BFLA 只能减少 `T_prefill_attn` 的一部分；历史 7221-token prefill 的某次 Q8 attention kernel 合计约 827ms/3.83s GPU 时间（仓库记录），说明在该场景即便注意力无限快，GPU 时间上界也只有约 1.28×。超长文本 attention 占比可能增大，必须实测。

`TPOT = T_weights + T_GDN + T_softmax + T_refresh_amort + T_graph/launch + T_sample + T_queue`。active cache refresh 的 P95/P99 可能集中在窗口边界，不能只报平均。`T_refresh_amort = (T_anchor_score + T_topk + T_reconstruct + T_publish)/I` 是均摊，P95 是否出现 spike 取决于 I 与请求节奏。MoE 专家命中、native lookup 接受率改变了实际模型 forward 次数，必须同时报 accepted/verified rows 和输出 token，不将模型复读导致的 copy hit 算作 kernel 提速。

---

## 4. 模块拓扑：最小完整核与明确的所有权

### 4.1 L0 到 L3 的约束不可改写

遵守仓库 `AGENTS.md`、`.agent/skills/feature-modules/SKILL.md` 中现有栅栏：L0 read-only upstream 和固定 Dobby；L1 可选纯库，不依赖 L2；L2 每项独立 `features/<name>` 模块，CMake 声明与 runtime descriptor 同名；L3 可执行产品显式 `herd_attach_features`。仅靠 linker section 生效的目标使用 OBJECT，不能用 STATIC；descriptor 使用 `[1]`、aligned(8)、null anchor、retain；全进程只有 `constructor(102)`；不加早期动态注册；保留 atomic/无动态初始化、目录作用域 hook flags、DEFINED 与空串校验、未知 owner/未解析 seam fail-closed。不能在 registry 中新增「所有 Qwen35 专用」全局对象。

当前 registry 负责安装和选择，不是运行时拦截链的 middleware。不建立互相替换 trampoline 的模块栈。产品端仍通过原有 installer 安装唯一 seam owner。新增构建依赖需要遵循 `HerdFeatureModule.cmake` 的 `DEPENDS`：build-time `HERD_FEATURES` 是闭合集合，不自动拉 deps；runtime selector 会解析依赖闭包并拒绝显式排除依赖。两者不同，测试与文档分别说明。所有新模块 `DEFAULT OFF`，没有一个因为编进二进制就改变行为。

### 4.2 推荐目录（拟新增，不代表现有）

```text
features/
  kv-runtime/                 # 唯一 Softmax cache ABI / lifecycle adapter
    CMakeLists.txt
    include/herd_kv/{geometry,layout,view,codec,index,plan,epoch,archive}.hpp
    src/{module,seams,engine_context,allocator_bridge,dispatch,archive}.cpp
    tests/                    # baseline, ownership, batch, fork, archive, fail-closed
  saw-int4/                   # pure codec and GPU dense-attention provider
    CMakeLists.txt
    include/saw/{codec,attention}.hpp
    src/{codec,score,value,prefill}.hip
    tests/{codec,attention,recorded}_test.cpp
  bfla-v2/                    # transient prefill index + sparse tile provider
    CMakeLists.txt
    include/bfla/{indexer,selector,plan,attention}.hpp
    src/{indexer,selector,sparse_prefill}.hip
    tests/
  hachiware/                  # persistent SCB/EB/active policies
    CMakeLists.txt
    include/hachi/{routing,factor,anchor,active,archive}.hpp
    src/{routing,planner,seal,refresh,archive}.cpp
    src/{factor_ops,anchor,active_gather}.hip
    tests/
  leapquant/                  # GDN lifecycle + recursive math; not KV layout
    CMakeLists.txt
    include/leap/{window,compensator,codec,state,checkpoint}.hpp
    src/{state,lifecycle,module,seams}.cpp
    src/{readout,commit,quantize}.hip
    tests/
  # existing core, turboquant-kv, yarn-rope, dflash2,
  # stable-checkpoint, resident-trim remain during migration
```

可以把纯算术 helper 放到对应 feature 的 `API_SOURCES` 或 L1 `modules/`，不在 L1 引入上游 engine header。`kv-runtime` 包含 upstream adapter，但 codec、index、factor 和 GDN 数学单测不依赖 Qwen35。新算法不各自 `#define private public` 穿透引擎；如既有 overlay 使用的访问方式是必要的，把该适配集中到少数 adapter TU（遵循固定 ABI 与编译选项），让算法代码只收 view。采用何种合法的访问实现需在 P0 ABI spike 验证，不为绕过访问控制修改上游。

### 4.3 依赖方向

```
                         L3 strata-poly
                               |
                    herd/core descriptor loader
                               |
                  +------------+--------------+
                  |                           |
         Softmax kv-runtime seam owner    leapquant GDN owner
                  |                           |
          typed message/port interfaces       FP32/quant state port
        +---------+---------+---------+
        |                   |         |
    saw-int4             bfla-v2   hachiware
    row codec           index+plan  SCB/EB+refresh
```

逻辑依赖是单向接口调用；CMake 可以用 `kv-runtime` 的 API-only target 供 providers 编译，runtime descriptor 的 `requires_` 表示 `saw-int4`、`bfla-v2`、`hachiware` 依赖 `kv-runtime`；adapter 不在编译时依赖所有 provider，而是在加载后验证显式组合和 provider descriptor。接口注册采用一个可审计的初始化/组装动作，不能再添加第二个构造器；可以在已有 `on_loaded` 阶段准备不可变 provider 集合，再由首个 engine open 读取。**需验证实际 loader 调用时序**；如 `on_loaded` 在安装后，而 adapter preflight 早于 provider 注册，则 preflight 仅检查选择/冲突，首次 `Engine::open` 校验完整 plan。不要在 preflight 获取 GPU、分配 GPU buffer 或依赖尚未完成的模型 load。

一个编译/运行计划只允许一个 dense codec owner；BFLA 与 Hachi 可以独立于 SAW 使用 Q8 provider（先把 Q8-compatible path 验证），不硬依赖 SAW。正式 stack 选齐四算法。独立组件可以作为离线库编译测试；即使用户编译 `all`，选择冲突组合也必须具名拒绝。`turboquant-kv` 与任何真正启用新 KV provider 的 `kv-runtime` 不共存；若只有 module descriptor 被选择而其模式 unset、零 seam，要定义清楚是拒绝仍更简洁，建议默认拒绝组合，不基于其当前无钩条件猜测未来行为。

### 4.4 单一 adapter 的职责契约

唯一 owner 接受 Engine 生命周期消息、把上游形状与内存 handle 转换成 `CachePlan`、调用纯组件并提交事务。它没有 rank policy 或量化数学。每个 Engine 的上下文通过 RAII owner 实例管理，基于已验证的对象/序列绑定生命周期；**不能全进程持有 `map<void*, Cache>` 却没有析构清理和 address-reuse token**。如果上游没有可 seam 的稳定析构/关闭事件，必须通过产品 driver 管理明确 owner 或将新功能限制为进程一次 open，具名拒绝重开；不默默保留 dead pointer。初始化失败时先撤销设备资源再返回错误，不保留半初始化 provider。

建议值对象（伪 C++，不是已经编译的头文件）：

```cpp
namespace herd::kv {
enum class Domain { RawProjection, NormPreRope, PostRope, RotatedPostRope, Value, RotatedValue };
enum class Format { F16, Q8Native, SawS4V1, SawS4V2, FactorFp16, ActiveF16 };
struct Geometry { int layers, q_heads, kv_heads, head_dim, rope_dims; /* checked map */ };
struct SeqKey { uint64_t engine_generation, seq_generation; uint32_t slot; };
struct RowRange { uint64_t first, count; };  // half-open; checked sum
struct Epoch { uint64_t seq_generation, committed_tokens, layout_generation; };
struct DeviceView {
    void* data; size_t bytes; size_t row_stride, head_stride;
    Format format; Domain domain;
    RowRange range; Epoch epoch;
};
struct AttentionRequest {
    SeqKey seq; int layer_id; RowRange queries; Epoch epoch;
    // explicit actual positions, causal mode, Q, raw/decoded K,V views, output, stream
};
struct WorkspaceGrant { size_t bytes; uint64_t generation; /* borrowed span + completion fence */ };
}
```

正式实现用 `const` 区分 read view、write view；views 是借用，不得在跨步任务里无限留存。所有权只属于 allocator/cache store；message 传 `SeqKey + Epoch + Range`，防止地址已释放但仍像合法 pointer。错误类型区分 invalid config、unsupported shape、stale epoch、oom before mutation、io failure、numerical invalid、internal invariant。CLI 环境变量仅在启动解析一次，之后 plan 不可变（运行时 budget 可由 planner 在明确 phase transition 下变化，不读取任意 `getenv` 决策）。

### 4.5 端口最小集与提交顺序

| 端口（设计名） | 输入 | 输出/所有权 | 禁止行为 |
|---|---|---|---|
| DenseCodec::encode | 经过规定域转换的 K/V、可写 span | packed row & scales | 不选 token，不改 seq cursor |
| DenseCodec::attention | Q、只读 rows、mask/positions、scratch grant | O 与 m/l stats | 不保存历史、不跨序列读 |
| PrefillSelector::plan | Q tile、post-RoPE block index、visible bound | ephemeral SupportList | 不删除持久历史 |
| StructuralStore::seal | 已提交段、独立原始样本、budget | immutable factor/EB manifest | 未验收不释放原始状态 |
| StructuralStore::refresh | anchor Q、committed manifest、capacity | next active bank | 不直接修改已在 graph 使用的 bank |
| RecurrentStore::step | GDN per-head inputs、sequence key、position | O、pending tuple/next window | 不提前提交 speculative token |
| Archive::save/restore | immutable snapshots + identity | 原子持久化/验证结果 | 不按相同 row width 直接信任 |
| SchedulerBridge | 当前 phase、real usage、bounded grants | admission 或拒绝 | 不改变路由，不越权驱逐专家 |

一个 token/一个 prompt chunk 的生命周期：prepare → reserve → execute → validate → commit → release。只有 commit 推进 `committed_tokens`，此前写入不可被其他 session/anchor 列表读取。GPU 异步失败后不能承诺完整事务已经提交；轻微错误（分配拒绝且无写）可回到原表示上的保守路径，写入后失败应使该会话标记 poisoned，从最后有效 checkpoint 重放或返回具名错误。用户内容绝不被另一个请求的缓存替换。

## 5. SAW-INT4：先把稠密 KV 的新格式做成完整闭环

### 5.1 从论文原理到本机契约

论文 SAW-INT4（Jia et al., arXiv:2604.19157）把旋转和 token-wise INT4 量化融合进可分页的 KV 存储，目标是压缩但不过度增加服务复杂度。官方实现提供 K-only 及 K+V Hadamard 开关。其 CUDA/FA3/Triton 结果不是 gfx1030 的证明。这里选择可移植的 block-diagonal Walsh–Hadamard 旋转，保留 per-token、per-physical-head scale；精确 scale convention、quant endpoint、nibble 顺序在本设计中定义成 **Herd-SAW-S4/v1**，它不是承诺与官方文件二进制兼容。对照论文代码后需记录差异与匹配实验，不能因为名字相同省略验收。

设行向量 `k,v,q`，H 为单位正交 Hadamard（每个 b×b block，b∈{16,32,64}，归一化为 1/√b）。`HᵀH=I`，标准 Sylvester 实现 H 对称。对 post-RoPE K 与 Q 同时作 `k'=kH, q'=qH`，内积保持 `q'·k'=q·k`。若 V 旋转，`v'=vH`，softmax 权重不依赖 V，输出 `o'=Σw_i v'_i`，`o=o'Hᵀ`；逆旋转在 split-K 合并后一次完成，而不是每历史 token 一次。Hadamard 不与 RoPE 任意交换：对 Q/K 必须先遵循现有 RMS norm/rope/YaRN，再旋转。SCB 保留 norm-pre-RoPE K，不得把 SAW-rotated K 直接送进联合 SVD；需要用正确域的 view，或作为特定对照反变换/反 RoPE（不能恢复先前量化丢失）。

以 16 为默认块阶只是设计初值。b=16 的归一化是 1/4，二进制精确；b=32 的平方根需 FP32 常量；b=64 的归一化 1/8。变换可按 32-lane subwave 两个 16-block，避免跨 wave shuffle。随机符号不属于最小版本，除非官方版本/对照证明必要；加入后需要旋转 identity 中记录固定 sign table hash。不能把现有 Turbo 的 `s1/s2`、Lloyd-Max 码本和 SAW 的线性整数码混同。

### 5.2 字节格式与量化边界

本设计候选的对称 S4 定义：`s = max(abs(x))/7`，`n = clamp(round_ties_to_even(x/s), -7, 7)`，`-8` 保留为非法码（诊断/格式检查，可有独立版本支持 [-8,7]），pack 二补码低 nibble 在前。解码 `x̂=s*n`。对全零行 `s=1`、codes 全零；非零行的 scale 若经 FP16 舍入成零或非有限，选择可表示的正 scale 或明确提高到 FP32 scale variant，不能产生 inf 或除零。精度优先：真正编码使用**最终存储的** scale 计算整数码，避免 encode/decode 的 scale 不同。对 NaN/Inf 输入显式报数值错误，不能靠 max 归约吞掉；对于极小/极大的 scale，报告分布并在启用生产前选择 FP16/FP32 一种确定格式。不得每行暗中改变 scale 字节宽度。

| 设计格式 | 代码与 scale | 每向量 | 每层 token | 说明 |
|---|---|---:|---:|---|
| `saw-s4h16-f16-v1` | 128 B packed + 2 B scale | 130 B | 520 B | 主候选，scale 独立数组便于对齐 |
| `saw-s4h16-f32-v1` | 128 B packed + 4 B scale | 132 B | 528 B | scale 动态范围对照 |
| `saw-s4g64-f16-v1` | 128 B + 4×2 B scale | 136 B | 544 B | 质量回退候选，不等同默认 paper |
| `saw-s4g32-f16-v1` | 128 B + 8×2 B scale | 144 B | 576 B | 分组对照，显式不同 format id |

`h16` 表示旋转阶数，`g64/g32` 表示量化 scale 分组。磁盘规范定义 little-endian，不依赖 C++ struct padding。GPU 采用 SoA：K codes `[physical_row][kv_head][128]`，K scale `[row][kv_head][nscale]`，V 同理，两个 codes base 至少 128-byte 对齐；scale base 16-byte 对齐。逻辑 row 520 不等于 GPU `sizeof` 一个 packed C++ 结构，不要用 `reinterpret_cast<...>` 依赖未承诺的 alignment。`kv_alloc` 的 per-row 分配和 `seq_buf` 指针映射需要根据实际 upstream contract 复核；优先复用既有 Turbo 分配手法但显式验证 stride、sequence aliasing 和 bind 重入。

量化 oracle：对 scale 有效且未 clamp（由 rounding 约束可通过测量确认），每元素误差上界约为 s/2（另有 scale 计算和舍入误差）；旋转的 L2 等距让 `||x-x̂||₂=||xH-Q(xH)||₂` 成立。若 FP16 scale 舍入导致最外元素 clip，oracle 应直接计算 actual residual，不使用无饱和上界替代真实误差。`q'·e` 的绝对误差 ≤ `||q||₂||e||₂`；多 token attention 的非线性变化必须测 logits/任务。量化器本身的 oracle 只保证该格式实现正确，不能保证它适合所有 head。

### 5.3 Append 路径

输入 `AttnInput{raw K, normalized pre-RoPE K?, post-RoPE K, V, absolute pos, seq}` 来自当前层 projection。必须保留上游 gate/输出投影和 query norm；SAW 只写缓存，不改 RoPE。第一次 SAW-only 可在 `Qwen35::attn_store` 的单一 owner 内按既有 Turbo 路径获得 `k_,v_`；当 Hachi 需要 pre-RoPE capture 时，按 §9 的方式额外得到规范化但未旋转的 K，不从新量化缓存逆推原始值。对一批行执行 `rotate-and-quantize-K`、`quantize-V`（旋转开关可选）。每个 workgroup 处理一个或多个完整 physical head：load fp32/fp16，subwave WHT，max reduction，scale convert，量化，pack，写 scale 和 codes。所有行的 source index 从真实 n/pos 或 recorded device `at` 读取，尾行谓词显式限制；在写之前验证 reserve 范围。Graph 模式不能把 captured host `pos` 当 replay 的位置。

必要的快路径：新 token 的 post-RoPE K 同时用于当前 query 时，可以直接保留原始高精度小块，避免马上 encode 又 decode；但这样 current token 与历史 token 的精度不同，作为独立 `hot-tail` variant，第一版默认只使用单一 SAW row 以便和 oracle 比对。不能把同一 token 既从 hot-tail 又从 packed cache 读入 softmax。

### 5.4 Decode：整数码是存储格式，不强制将 Q 压到 INT8

核心目标是正确且低开销的 attention，而非让指令看起来低精度。第一条可工作路径是：Q FP32 做一次 H；K INT4 在寄存器里 unpack 到整数/FP32，scale 乘在 dot reduction 后；V INT4 解包后乘 scale/softmax 权重并 FP32 累加；merge 后 V 若旋转只逆一次。此路径与高精度 Q oracle 对齐。不依赖 MFMA/WMMA，也不默认量化 Q。第二条实验路径可以使用 `sdot4`：Q' 按一致 group 量化 INT8，K nibble sign-extend 到 int8 lane，`dot4` 累加 int32 后乘双方 scales。因为新增 Q 误差，必须作为独立算法开关、独立数值验收，不能称为纯 SAW 的等价优化。gfx1030 intrinsic/ISA 生成需实际 disassembly 和 profiler 证明；编译器不支持时走 FP32 路径并记录。

Softmax 的稳定在线状态以 `(m,l,u)` 保存：m=max scores；l=Σexp(s-m)；u=Σexp(s-m)*v。合并两块 A,B：m'=max(m_A,m_B)，l'=exp(m_A-m')l_A+exp(m_B-m')l_B，u' 同权加权。空块状态定义 `m=-∞,l=0,u=0`，合并时先检查 l=0，避免 `exp(-∞-(-∞))=NaN`；全部为空属于调用契约错误（causal self token 至少可见），不可用零向量掩盖索引 bug。最后 `out=u/l`。相对 reference 在归约顺序变化时不要求每位相同（特性关闭仍要求逐位一致）；用明确容差和全模型质量 gate。

GQA 复用 K/V：每个 physical KV head 被 8 个 Q head 读。先保证 per-Q-head 的 baseline，再优化 pack 解码共享。一个 workgroup 可能处理 8 heads 与若干 keys，若过少 workgroup 导致 decode underoccupancy（仓库历史已观察），按 key range split、Q head group split 提高并行度，不无条件强制 8 合一。对于 long decode 选 `split_count=min(cap,ceil(keys/target))` 或经过 profile 的策略，partial record `(m,l,256 accum)` FP32，约 1032 bytes per Q-head split（不含 alignment），64 splits ×16 heads ≈1.008 MiB/row/layer active scratch；只需共享 scratch，不为每层永久分配。批量序列使用 `grid.z` 或明确 row descriptor，不能用同一 `pos` 推导所有 sequence 的 bounds。

### 5.5 Prefill 与 SAW 的耦合

稠密 prefill 先保证 native GEMM/tiling 的吞吐，不让每对 query-key 再 unpack 一遍。可做 `dequant_tile()` 到 bounded FP16 staging（按层/块复用）并调用既有可用 GEMM；或实现 packed tiled dot 与 value GEMM。仓库早期 Turbo 内循环做标量 unpack 导致 prefill 退化，必须用真实 kernel ledger 证明选中的路径。第一版不将 `score_` 从 64 MiB 加到 512 MiB 强行放大 chunk；目标是用 tile-local online softmax 降 workspace，旧 score fallback 只在 native Q8/保守模式保留且独立统计。BFLA 使用同一 row reader 端口，不复制 SAW 解码算法，但需要明确 Q/K 的旋转域：索引器按 post-RoPE（原始或标明的 dequant）工作，attention 中可以在旋转域算完整内积；不能一边 Q 原域另一边 K 旋转域。

HachiWare Active/EB 的 V 若采用 SAW rotated-V，则从不同格式读取时统一到同一 output 域再 merge。方案 A 默认 Active FP16 原域，EB SAW K-only，V 原域 INT4；可以在各块 dot 内分别处理 Q transform，accum 都为 V 原域。方案 B 所有 Active 也编码成 SAW，统一 rotated-V 累积，减少带宽但叠加低秩与量化误差。首版选择 A 并保留 B 实验。不要对 HachiWare 共享因子直接施加 SAW 的 per-token-per-head codec：因子不是 head_dim 256 的 K/V 行，量化一个 A 会同时影响多个层；若将来要做 factor quantization，新增独立误差证明与 format id。

### 5.6 最小交付与拒绝条件

S0：CPU reference 的 rotate/pack/dequant、数值 oracle、精确 bytes、FP16 scale 边界、负码/零码、range checks。S1：HIP encode/decode 小 shape，和 CPU codes/scale 按规定 rounding 比较。S2：全支持 attention，resident single seq，与等效量化的 CPU float64 reference 比较。S3：prefill/recorded decode/batched step/序列 copy/快照 save+load；关闭模块回原生。S4：在当前 262K 和 512K 配置分别作 lazy growth，证明真实内存、短/长质量、速度；与 Turbo4K3V 对照。S5：生产切换后删除旧 Turbo hook owner，保留历史数据和 rollback 构建，直到旧格式窗口到期；不同时存在两个可写 owner。

建议验收优先级：长生成质量相对 native Q8/FP32 达到仓库 mean KL≤0.01、max≤0.1、top1≥0.95 的起始门（扩充样本后使用完整集合，见 §15）；短流 throughput ≥ 当前 Turbo 的 0.95 倍；长 prefill 无回归；若不满足，先保留 Q8 provider 或 FP32 scales/更细 group，不调小 V 到 3 bit 来追数字。S4 必须同时给出 SAW 与 Turbo 的容量差额，不能只与 FP16 比。

---

## 6. BFLA V2：真实 prefill 路径上的临时稀疏计算

### 6.1 原方法、适配范围和局部误差

BFLA V2（Wu et al., arXiv:2605.12193v2, 2026-10-26）用训练无关的 compact post-RoPE Q/K index、query-tile 共享支持集和随可见长度增长的 Ratio-K 选择，实际 attention 在所选 tile 内按 token 计算，不把 index vector 当 K/V。原实现使用 FP8 index 和 NVIDIA 后端；gfx1030 没有可假定的原生 FP8 矩阵指令。这里移植的是选择策略和 block-sparse semantics，初期以 FP16/FP32 或 INT8 compact feature 作为 RDNA2 的 index provider，不能称已经复刻其 FP8 排名。原论文的 determinisitic Lightning-style feature 需按固定代码和公式核对；如果 P2 仅实现 mean/投影 index 作为 oracle 控制，命名 `block-sparse-reference`，完成原机制和质量验证后才称 `bfla-v2`。

固定 Q/K/V 时，full softmax 权重 p_i，保留集合 U 的质量 `P=Σ_U p_i`。忽略的质量 ε=1-P，dense 输出 `o=P o_U + ε o_D`，sparse 输出 o_U。`||o-o_U|| ≤ ε(||o_U||+||o_D||) ≤ 2ε max_i ||v_i||`。这个界要求相同的 Q/K/V，不能拿量化或上游稀疏引起的不同 hidden states 套用；实际系统多层传播会放大误差。index 的 score distortion 可用与真实 block relevance 的排序差异和 retained mass 测量，不能只报 top-k 召回的几何重叠。

目标：在已有 context 序列上减少 prefill attention 的二次工作量，同时保留每个历史 token 的逻辑存在（如果 Hachi 的上轮 EB 已永久淘汰，就只能访问剩下的历史，此为组合的显式限制）。短 decode 一律不进入 BFLA planner；speculative multi-row verification 即使 n>1，也不等同 prefill，要根据 upstream call mode 而非 `n>=2` 区分。prefix reuse、chunked prefill、跨轮追加也要用真实可见长度，不能把 prompt 起点假设为 0。

### 6.2 Index 数据模型

对 layer、seq、physical KV head，每个连续 token block `[b*B,(b+1)*B)` 维护 compact Key feature `F_K`、valid count、min/max abs position、epoch。B∈{64,128,256} 作为实验变量，主初值 B=128；tile Tq∈{8,16,32}，主初值 Tq=16。特征维 dI∈{16,32,64}，初始 32，index dtype FP16（2 B）或 INT8（1 B + scale）。使用 FP32 累加生成 feature，然后存 compact，区分 index approximation 和真实 attention approximation。Index 不复制完整 Q/K/V；GQA 两个物理 K index 可供对应 8 Q heads 共享，但 query feature/列表可以按组或每 head 生成，后者显存和 top-k 成本高。原论文 query-tile sharing 的确切 head group 粒度需要核对，不强行使用 16 Q heads 的均值，因为不同 Q heads 的 attention patterns 会互相抵消。

以 512K、B=128、dI=32、2 heads、10 layers、FP16 index 为例，payload =4096×32×2×10×2≈5 MiB/seq，加 metadata。它小于完整 K，但如果为每个 query tile 存满 `#keys_blocks` score，`N/Tq` × `N/B` × H × 4 B 可达数 GiB，不能一次 materialize 全矩阵。按 bounded query tile 批次流式 scoring/selection，只保存当前 batch 的 candidate list 与 scratch；head dimension 和 scale 用明确单位。Index entry `valid_count` 必须在 append 事务 commit 后更新，未满 block 可以单独构建 partial index 或强制 mandatory；回滚后 invalid suffix 不能继续用旧平均。

建 index 的输入是 post-RoPE K，不能把跨层 pre-RoPE SCB factor 当同一特征。在 SAW 历史中可选择写入时从原始 post-RoPE K 建 index，避免误差；真实 attention 读取 SAW dequant rows 时，index 与 attention 来自不同精度但仍在同一 logical positions 上，保留 retained mass 监控。BFLA-alone Q8 baseline 可在 encode 前收 index；Hachi seal 后完整索引应标注可访问 token 类型，EB 删除位置不能仍被 planner 当有效。初版 Hachi post-seal 的 prompt edit/new turn 使用稠密可重建视图或明确重放原 prompt，避免让 BFLA 稀疏索引在不完整历史上盲目选择。

### 6.3 选择器与 mandatory 规则

对每 query tile，计算可见 K blocks 的上界 `n_vis=ceil((max_q_position+1)/B)`（前缀起点非 0 仍使用 absolute logical positions）。候选预算 `k=min(n_vis, clamp(ceil(ρ*n_vis),Kmin,Kmax))` 是本设计用于 sensitivity 的 Ratio-K 形式；ρ、Kmin、Kmax 的论文默认值和 block semantics 在 P2 固定版本核对后填入 profile。Sink、最近 blocks、包含当前 tile 的因果 block、尾部 protected queries 必须保留；如果 mandatory count > k，实际预算上升到 mandatory count，或直接走 dense（记录），不能丢 mandatory 来满足名义稀疏率。Protected tail（例如最终 32/64/128 queries）走全支持，按**整 prompt 本次输入范围**而非每个 chunk 最后几行触发；如果 end position 不可知则使用保守 tail rule 并标出额外 dense 代价。

步骤：1. 根据可见 bound 枚举 active/available blocks；2. 对每个 Q head/tile 得 compact score；3. 以确定性排序 `(score descending, logical_block_id ascending)` 选择非 mandatory top-k；4. union mandatory，去重；5. 按物理 block 地址可选择重排以 coalesced 访问，但需保留 logical positions；6. 对每 query row 应用 token-level causal mask；7. 校验 every row 有可见 token；8. 发布 ephemeral SupportList。list 的生命周期仅当前 attention call 或同 epoch 同 query tile 重用，不能保存给下一轮；不同 seq 不能共享指针但 immutable common prefix index 可以在验证 model/rope/codec identity 后共享（后续优化）。

选择器若用近似 INT8 index，对 score ties 可用 FP32 rerank 对少量边界候选或启用保护块。先实现 CPU oracle full sort，再设计 GPU hierarchical top-k（小候选可 bitonic/warp reduction，大候选两段 partial+merge）。`Kmax` 较大时 sparse list 的排序开销可能超过 tile 节省，需 break-even gate。索引器输出不可纳入持久 `CachePlan` 的删除字段。日志记录 `visible_blocks, selected_blocks, mandatory_blocks, protected_rows, index_us, select_us, compute_us, retained_mass_sampled`，不记录完整用户 prompt。

### 6.4 HIP 稀疏 attention 的最小数学核

以 query tile×KV block 的矩形单位执行。每个工作组接一个 `AttentionRequest` 与 `SupportList` slice；读取 Q（可重复使用到寄存器/LDS），逐 selected block 加载 K/V（FP16 或 SAW view）。用 FP32 dot 和 scale/causal mask 更新在线 softmax `m,l,u`；在输出层处理上游同样的 attention scale、gated output、transpose/layout。块内每 token 用原始 logical pos 做遮挡，不使用 block 排序号或 packed row index；当 query tile 包含未来 key 的同 block，不能整块放行。最后 split/merge 得 O；空候选检查与 §5.4 同。全支持 list 必须与同表示 dense attention 通过 oracle（softmax 归约差异容差）。

避免在 score 上预乘/预加错误的 YaRN scale：上游 head_norm_rope 产生的 Q/K 与 attention score scale 保持一致，不能重复应用 mscale。对于 SAW K rotated，索引器需要 norm-post-RoPE 特征，dot kernel 的 Q 应旋转同 H；可以用等价 inner products 对照原域 oracle。混合 Active F16 与 SAW EB 时按 reader domain 分支，同一 tile 中仅允许类型一致的 spans，块合并数学相同。

RDNA2 重点：无 native tensor core，传统 dense HIP rocBLAS/GEMM 可能高度优化，而 sparse scalar dot 的每 MAC 成本较高。粗略节省 `(1-f)` 的 pair 数不等于 `(1-f)` 时间；测出 `c_dense` 与 `c_sparse` 每 retained pair cost。break-even 条件 `T_index + T_select + T_sparse(f) + T_extra_copy < T_dense`，若 `T_sparse ≈ f*(c_sparse/c_dense)*T_dense`，则 `f < (1-overhead_fraction)/(c_sparse/c_dense)`。若 sparse 逐元素成本 3 倍，retained fraction 必须明显低于 1/3 才可能赢。保护尾与 mandatory 增大实际 f；短 prefill 或高保留率直接走 dense，**这是 profile 明文允许的 fallback，不是未装 hook**。附录 D 给出 pair 上界与该 break-even 计算，不当性能实测。

### 6.5 调度策略：避免再次掉入 chunk=4 的坑

仓库原始 `chunk_` 受 16 Mi floats 的 score budget 与 max_context 反比限制，在 262144 时可能是 4（实际 min/window 约束要按代码计算），512K 更小。BFLA 不分配 `Tq*H*max_context` 的 dense score，因此可在 adapter 中使用独立 bounded tile scratch 与新的 `prefill_tile_rows`，但不能修改 upstream `rows_`, `buf_rows_` 或越过投影 buffers 实际容量。先从实际 `attn_run` call graph 得到 n 和 scratch span；如果 upstream 以 n=4 调用无法组成 16-row tile，不可在函数内部读未来 Q。需要在更高一级真实批处理入口或 upstream 允许的 batch path 里获得 Q/K/V；若没有可用 out-of-line seam，必须明确 BFLA 的最小 delivery 只能加速该调用形态，或设计产品驱动而非伪造 tile。先用 seam hit/callmap trace 测 7k/32k/128k/262k 的实际 n 分布，再决定最小修改点。不能将 CUDA FA3 entry 当 HIP 已存在的 `attend_batch` 真实符号。

大 prompt 的 index 只写一次/增量，避免每 query chunk 重新读整个 K 构建。对当前 append 的 partial block，保留实时可见状态；prefix 从 snapshot restore 时重建 index（基于正确 cache domain），只在需要 prefill 时做，不能给短 decode 引入额外延迟。若 context/seq change invalidate 所有依赖 suffix 的 index。中止时清除 tentative index 更新。

### 6.6 BFLA 交付闸门

B0 CPU deterministic plan 与 dense-reference；B1 HIP compact index + full support sparse kernel（无 approximation，验证正确性）；B2 Ratio-K、mandatory、tail、chunked prefix 等；B3 profile 真实 GPU、sparse 稀疏率 sweep；B4 SAW/BFLA 组合，检验量化与稀疏是否叠加；B5 Hachi 后续轮次的访问集合，必要时明确 replay path。目标：7k 不回归；32/64/128/256K 由实测确认收益，建议 128K TTFT 至少改善 15% 且长质量门通过才默认启用。512K YaRN 为独立 profile，不以 128K 外推。全支持时不能永久删任何 token，所有历史 K/V 数量和 hash（同表示）不随 sparse selection 改变。

---

## 7. HachiWare：把结构冗余放进可重建、可验收的存储

### 7.1 论文与 Sage 的差异

HachiWare（Shao et al., EMNLP 2026，§3、Appendix A）先用 offline semantic retrieval score 对 Query head 打分并在 GQA 映射上聚合到 KV head，选 SCB；其余进入 EB。SCB K（pre-RoPE）和 V 分别跨层 concat 做一次 SVD，低秩保存。EB 保留选中的原始状态、不可逆删除其余；decode 通过同层 anchor K 的 affinity 形成共享 logical ordering，按 κ 重建 SCB active，EB 从仍有的条目 gather。论文对不同模型的 16×/32× 指标与吞吐来自不同 head 数、NVIDIA GPU、batch 上限。Sage 只有 20 个物理 KV heads，且当前单卡、GQA 8:1、混合架构。论文常用 32 SCB、2–4 anchors 不能直接填配置；本设计 M=4/8/12 等搜索，anchor 1 或 2，同层候选，若不足则保守拒绝/扩大 SCB。论文 key/value rank 比 2:3 是候选，不是必须固定。

HachiWare 包含 offline 语义标定。它不需要模型训练，但需要有 answer span/标注的参考任务，不能称完全无需任何校准。若没能生成经验证的 Sage-specific head routing，HachiWare 不进入生产 profile；可以先以全 SCB 或随机/均匀 head 跑数值实验，必须命名 `routing-control`，不冒充语义分支。此处也不在设计阶段生成假造的 head map。

### 7.2 离线 head 标定

单独工具 `tools/calibrate_hachiware.py`（拟）驱动未修改的 native Q8/FP32 baseline，真实 tokenizer，构建与任务独立的合成检索及多轮样本：needle、multi-key、multi-query、跨文档引用、晚提问、同词异义、多语言、代码变量追踪。记录目标答案 token span 的 logical positions 与 query positions，用 bounded attention tap 采样对应 Full Attention 层的 normalized Q、post-RoPE K 或在设备端直接累计 attention mass/命中统计，避免把全 logits `N²*16` dump 到 host。精确 scoring definition 与论文 §3.1 对齐后固定版本；设计候选 `score_Q[l,h]=mean mass on answer-relevant tokens` 可作为可解释控制，按每样本/类别先归一，不能把答案长度或重复样本权重误当语义能力。

`score_KV(l,m)=mean_{h mapped to m} score_Q(l,h)`（论文 GQA 聚合）。同一物理 KV head 的 8 Q head 不可被分到两个不同 cache 格式；平均可能掩盖单个关键 head，记录 max/variance 并以保守路由作为消融，主方案用论文 mean。按 `(score descending, layer_id asc, kv_id asc)` 稳定排序。训练/校准样本与验收样本隔离，固定 seed、数据 hash、GGUF hash、tokenizer hash、rope identity、采样策略，文件含 20 rows 以及全部 160 Q-head scores、置信区间/样本量。没有数据不填默认分数 1.0。

Anchor 选择在 SCB 内按论文 same-layer、score relative gap、weakest-score×√count 的思路。Sage 最多 2 个同层 KV heads。设 min=1/max=2 为本机候选（相对论文是适配），比较 single vs dual；若只一个 head 的多样性不够，宁可给两头预算或扩大保留集合。Anchor head 配置也按 layer 的实际全注意力索引，不把第 3 个 Full 层理解为 block_id=3。路由文件的 `model_hash` 和 `rope_profile` 不匹配时具名拒绝，不退回随机路由。

### 7.3 原始样本采集：必须抓对 domain

上游 `Qwen35::attn_store` 先 `lin_pair(wk,wv,...,kraw_,v_)`，再 `head_norm_rope(kraw_,...,k_norm,k_,...)`。Hachi 的 pre-RoPE 是 **规范化后未旋转 K**，或原论文定义的对应 states；Sage 的 head norm 不能遗漏。不能直接拿 `kraw_` 未归一化或 `k_` post-RoPE 去称 pre-RoPE。适配方案首选在 adapter 真实 projection 之后，调用与上游 norm 完全一致的纯 norm helper，得到 `norm_pre_rope`，用相同 input 与 upstream norm/rope 得 `k_`；抓取选中 physical head 的 K/V。在有 YaRN seam 时，post-RoPE 仍调用上游公开路径（实际符号/调用顺序由 probe 证明），恢复 pre-RoPE factor 后通过相同数学与参数转一次位置，不得二次施加 scaling。可以对 `inverse_rope(post_rope)` 做 reference 交叉检查，但只对未量化完整 K 且逆转所有轴/mscale 有效；不能用逆量化作为精确原始样本。

如果 `head_norm_rope` 本身是被 YaRN 接管的函数，adapter 不应再安装同一 seam。对于 capture 的 norm-only 纯函数，可复刻原公式并对 CPU/GPU 同源计算进行差分；如果要重用 upstream kernel 通过 n_rot=0，需要先确认实际合法参数与 mscale handling，不冒险传非法 geometry。图模式下 capture 的 device 地址稳定、位置来自 `at`，host append 索引只在调用外层事务建立。调试先关 graphs，以真正 hit map 确认所有路径。

数据存储 `CaptureSpool` 按 `(seq_generation, segment_id, layer_id, physical_head, token_range, domain)` 写块，设备 staging double buffers（只有在有空间且实测重叠成立时启用），异步拷到有界 host arena 或本地临时文件。完整原始样本是高成本且可能含用户语义，临时文件默认私有、请求结束清除，不写通用日志；文件失败/host budget 不足时继续使用 dense cache（前提 admission 允许）或请求具名失败。分块写入有 checksum/shape check；仅 committed rows 可进入 SVD。不能在 decode 的每一步重新拼全 prompt，不能隐式在另一台 GPU 算。

### 7.4 One-shot factorization 数学与资源路线

令选中 head 数 M，X_K ∈R^{N×Md}，X_V 同形。对 K 和 V 分别近似 `X≈U_rΣ_r V_rᵀ=A B`，A=U_r 或 `U_r√Σ`，B=ΣVᵀ 或 `√ΣVᵀ`；本设计固定 A=U_r、B=ΣVᵀ，存 FP16，实际规范使用 FP32 做 factorization/重建累加。为缓解 FP16 A 很小的范围，可实验 balanced factor 和 per-column scale（独立 format）。head 的 B slice `[h*d:(h+1)*d]`，不可误按 layer*head_dim 无视 SCB 排列。A 的一行对应 token 绝对位置，缺段时用 manifest mapping。对同一矩阵的 SVD sign/degenerate subspace 非唯一，测试比较 reconstruction、orthogonality、subspace projection，不要求 U/V 每元素与另一库一样。

最小 CPU oracle 使用 float64 `svd(full_matrices=False)`，只在小矩阵。GPU 长矩阵不构造 N×N Gram 或完整 X 副本。候选 randomized range finder / block streaming：令 `D=Md`, `r0=r+p`, deterministic Ω∈R^{D×r0}；按 token slabs 计算 Y=XΩ，采用 TSQR/小 Gram（数值稳定性需验证），可有 0/1 power iteration；得到 Q 或隐式块 Q，累积 `Z=QᵀX`（r0×D）；对 Z 做小 SVD，A=Q U_r、B=ΣVᵀ。可选择对 `XᵀX` 做小 Gram 但 D=2048/3072/5120 时空间/条件数和时间很大，Gram 平方条件数，不能默认使用。完整 one-shot 表示只在 prompt 结束一次联合分解；block streaming 是同一个整体矩阵的计算方式，并非分段改变数学。每次 pass 必须可以按同 token/head alignment 顺序读取所有 X；按层捕获的 spool 需要 tile transpose/gather，但在 bounded workspace 进行。

量纲：`N=262144, M=8,D=2048, r0=352` 时 `XΩ` 约 2*N*D*r0 ≈ 378 GFLOP（一次 K 或 V，实际 rank 各自），加正交化、第二 pass 和 SVD；FP32 GPU 实际效率、host IO 不能忽略。Y FP32 约 352 MiB，若整矩阵暂存可超预算，按块 QR 或 host spill。使用 HIP rocBLAS/rocSOLVER 在 gfx1030 的可用性必须实际探测（不要假定库带该架构的高效 solver）；可以采用 C++ 小矩阵 QR/Jacobi SVD 作 oracle，但 Xeon E5-2603 不适合直接对百万行大矩阵做 Python/CPU dense SVD。若设备没有相应 solver，先实现受控 rank 小的 out-of-core randomized algorithm；测得 factorization 超时则 Hachi 不能作为默认，允许明确实验档，不以低秩参数强行通过。

`FactorPlan` 在分配前输出 `(N,D,rK,rV,oversample,passes,rows_per_slab,device_workspace,host_capture,host_workspace,estimated_IO_bytes)`；若空间不足，不直接降低 rank（质量政策改变），而是选择另一个已经验收的 profile、增加 host spill 或拒绝。 `seal()` 为事务：prepare new factors → reconstruct audit sample → check finite, error, shape, ownership → build EB/anchor → construct initial active → commit new manifest → wait reader events → release old bytes。失败时只清理新分配；旧 cache 仍有效。遇到 irreversible EB 之前保留可回退的原始表示，直到新的逻辑 manifest 完成。不能因 GPU OOM 后继续使用半写的 factors。

### 7.5 Rank 选择与 rank budget 不等于质量目标

基于真实模型校准的谱和 downstream 指标选择。初始候选 rK/rV={64/96,128/192,256/384,384/576,512/768}，M={4,8,12,16}，κ={1024,2048,4096,8192}；必须满足 ranks≤min(N,Md)。低秩 error `||X-AB||_F/||X||_F`，奇异值 energy 和每个 head 的 p95 error 都记录；关键头误差不能被其他头平均掩盖。重建 K 再应用原始位置的 RoPE，再用真实 Q 评估 score/retained mass 与 output，V 按权重评估，不以 Frobenius alone 定夺。选择质量最好的通过资源门的候选，而非固定理论 compression ratio。P3 首次验收优先保守 rank/κ，超长显存不足则用 host/减少并发，不直接把全部 head 切 EB。

附录 C 的预算使用 FP16 因子、EB SAW 260 B/head/token + 4 B id、anchor Q8/FP16、Active 双 bank 与 tail，提供不同 M/rank/κ 对最终容量的影响。所有数值属于 post-seal payload，另有独立捕获峰值列；不能用 post-seal fit 判定 prefill fits。实验只运行 Pareto 前沿和质量导向的邻近点，不要求 GPU 暴力跑全部 budget grid。

### 7.6 EB、active 与 anchor refresh

EB 保留论文的不可逆 eviction 语义，必须使用正式离线校准/保留规则。候选保留预算 `κ_E` 与 active `κ_A` 分开，论文用相同预算，但本机可令 EB 持久稍大、active 较小以保留跨轮灵活性；这属明确变体。EB store 每 head 的 sorted logical id 与对应 K/V。初版 EB 的 K 为原 post-RoPE domain（SAW K-only 旋转后 packed）或 FP16 保守；V 采用 SAW 原域量化。对照 paper 的未量化 EB 时用 FP16；组合后的「retained original states」不能说逐位 exact。若 shared ordered list 中 EB id 被淘汰，跳过并继续选择仍存在的条目；绝不能以相邻 token 替代。sink/recent 选中规则先 union，超预算要拒绝或扩大，必须保证每 head 有效 self。

Anchor 使用同层 1 或 2 个 SCB 物理 K head 的 post-RoPE 状态，持久保存完整可重建历史上的 anchor K。paper 的 anchor cache 是额外辅助，不算入 low-rank only。当前 query 的各 anchor group 的 8 个 Q 向量平均 affinity，线性点积均值可以先求 group mean Q 再点积（无 softmax/非线性加权时等价；若采用论文变体需复核），降低 cost。Anchor Q/K domain 必须一致，使用 scale/YaRN 一次。将每个可用 logical token 评分后，把 sink/recent 与 generation tail mandatory 前置，稳定 top-order；无需全排序全部 N 若 top-k+后续 EB coverage 可通过 bounded adaptive list 获得，必须确保 EB 仍能填满。排序 id 使用 u32（512K 足够）但跨模块 cursor 使用 u64；校验 cast 范围。初始 refresh 使用最后 prefill token 的 anchor query，必须在该层计算时捕获，不能用 `q_` scratch 到最后层时的值。每 I 个**已提交** decode token refresh；拒绝 guess 不消耗 I。

关键因果问题：anchor layer 不一定是第一 Full Attention 层。当前 token 在到达 anchor 前，早期层已经需要 active keys，不能用尚未产生的当前 anchor query。本机首版采用 **lagged global ordering**：初始 bank 来自最后 prefill Q；本步在 anchor 采集 selector 后异步/同 stream 准备下一 committed epoch 的 bank，所有层在同一步使用同一个 old immutable bank（加本步新 token 的独立 tail）；只在 commit 后 publish，下一步使用新 bank。相对论文可能在 anchor 到达后对后续层立即 refresh，本设计明确是一拍滞后的适配，需比较质量与 query shift。严禁让同一步前半层用 A、后半层用 B 却没有明确一致性合同，也不额外跑一次模型取得未来 query。后续可研究 per-phase refresh variant，不能替换已验证行为。

ActiveBank 表包含 `epoch, history_segment_ids, selected logical ids, per_head span, K/V domain, refcount/event`；两 bank ping-pong。重建只对选中 A rows 与该 head B 矩阵乘法，FP32 accum → FP16，K 再使用每个 id 的 RoPE（包括 offset、partial dimensions、YaRN）。active 的 V 未旋转，和 EB reader 使用同域 accum。不能将从 factor 得到的近似行写回原始 capture 再分解，避免多轮累计压缩。Refresh cost 记录每次的 anchor score、top-k、gather、AB、rope、publish、bytes；比较 I=8/16/32/64 与 active budget。I 越大均摊越少但 query shift 更危险；没有测过长生成与跨轮就不选 64 默认。generation tail 最近 W_t 个 token 以原始 SAW 或 FP16 存在独立 ring/page 中，和 history active 去重；当超过 cap 时，不允许静默丢 SCB 可重建性。选择是 append a new sealed segment（标记 segmented extension）、重新从保存的完整状态 factorization（高成本）、或者触发上下文重放。研究版本可设最大 decode tail 并具名拒绝超过预算，生产须支持长生成或预先声明限制。

### 7.7 多轮、追加与分段扩展

论文主要 one-shot prompt compression。Sage 常用共享前缀和长代理任务，用户新问题可以使此前不活跃 token 变关键。SCB 可重建不代表 EB 可恢复。对于纯 append 到已封存 history：如果依旧保留原始 token ids 与同 tokenizer/model/rope，可选择重放全部 prefix 来得到真实新一轮 prefill；否则使用可重建 SCB 和保留 EB 做 continuation，质量需要单独评测（相当于 model 在受限历史上继续执行）。不可将新 prompt 作为完全原始 prefill 比较而隐瞒旧 EB 删除。默认 P3 research 档在 history edit（尤其已淘汰 EB）时 replay，重复利用只在 restore semantics 通过后开放。

分段变体 `HachiSegmented/v1`：按 committed chunk/epoch 例如 8K/16K/32K 的 segment 构建 K/V 独立全局跨层 factor，保留 segment id 和 `[first,count)`，anchor ordering across segments；保证每段 rank fits；短段可能没有净压缩（factor B 固定开销），planner 可保留 dense（格式 manifest 明确）。新段封存后释放该段 raw buffer；减少峰值，但历史 prompt prefill 不再是 one-shot 原方法。如果 prefill 仍要求每个 query 对所有旧 token 做 dense，需按段重建所需块并应用 BFLA，额外计算和近似可能抵消收益。作为 P6 可选，不拿它冒充论文的 16×。为了 512K 必须证明 full dense/SVD peak 的资源路径或 segmented/offload 的单独质量和速度，不能自动选择未验收变体。

### 7.8 HachiWare 的阶段验收

H0：校准文件 schema + GQA 映射 + synthetic truth，禁止 fake head map。H1：small exact SVD、post-rope reconstruction、active+EB gather、ordering CPU oracle。H2：HIP factorization tile + anchor/active，独立于 engine；一段 8K/32K raw capture 资源账本。H3：引擎单 seq one-shot（graphs off、无 speculative 的研究档），dense rebuild oracle；H4：window/keep/copy/fork/prefix lifecycle、graph 模式、BGEN。H5：组合 BFLA+SAW，64K/128K/262K 长质量与 TTFT/TPOT。H6：512K YaRN 或 segmented 研究档。每阶段须明确恢复/重放策略、old cache release 真实 bytes、峰值和 host spill。只在通过当前 rank/κ/routing identity 的真实 workload 后才可切生产。

---

## 8. LeapQuant V3：递归状态、窗口与补偿的完整表示

### 8.1 原方法及正确的递归

LeapQuant V3（Pan et al., arXiv:2609.38166v3，2026-11-16）对 GDN/KDA 等 rank-one update 型线性 attention，在窗口边界量化 residual，窗口内保留高精度更新，另外用少量高精度 rank-one compensator 保留 outlier structure，并作残差平滑。对 Sage 的 GDN 使用标量 decay（真实 kernel 的 gate 参数、归一化与布局需要确认），以 column-vector convention 表示：

```
S_minus = diag(alpha_t) S_prev
u_t     = beta_t * (v_t - transpose(S_minus) k_t)
S_t     = S_minus + k_t transpose(u_t)
o_t     = transpose(S_t) q_t
```

上游 `gdn_step` 还包含实际 q/k normalization、gate/decay 变换、epsilon、conv、output norm/z gating。以上是数学核心，不替代真实 GDN forward。第一版必须先用 native kernel 与 scalar reference 匹配 orientation（有的代码按 v×k 存），确认 output 读的是更新前还是更新后状态、β 与 exp(a) 的次序、head mapping。不得照抄某个公开 kernel 的布局并直接解释 `B.s`。

窗口边界表示 `S_0≈C D(Rq)+Σ_{j=1..c} a_j b_jᵀ`。这里 C 是行方向 smoothing scale 的对角矩阵（论文 Eq.7），`D` 是解量化，不是每步重新量化；compensator 是初始化 rank-one，不对应真实 token，不影响 token position、卷积历史或 sampler。窗口内记录实际每步 tuple `(alpha_i,k_i,u_i)`，其中 u_i 必须基于前一步 reconstructed state 计算，不能直接存原 v 代替 u。`Γ_{a:b}=diag(alpha_b)...diag(alpha_a)`；`S_p=Γ_{1:p}S_0+Σ_{j≤p} Γ_{j+1:p} k_j u_jᵀ`。每次输出通过边界+累计更新读出，只有 commit 到 W 边界才重建全矩阵、重新拟合 compensator 和量化 residual。不能在每次 query 时将完整更新状态写成 INT8（那是 naive baseline）。

数值稳定：GDN decay 通常非负≤1，实际 gate 从模型算；窗口计算用 FP32 cumulative products，避免通过两个极小 prefix products 相除获得 suffix（0/0）；直接 reverse product 或递推保留每个 term。若 underflow 到 0，它意味着相应旧贡献衰减，应在 oracle 与 native reference 的 FP32 顺序下比较，不将 alpha clamp 到人为更大值。β/normalization 不重训不改。对 KDA vector decay 的扩展 out of scope；Sage 用 scalar candidate，遇到未验证 shape 拒绝。

### 8.2 Compensator 与 residual codec

边界 `S_p` 用 c 个高精度 rank-one approximants `A_c B_cᵀ`，残差 `R=S_p-A_c B_cᵀ`。原论文拟合 dominant components，需核对 rank-one fitting 的实际代码策略和 residual smoothing 公式；第一版 CPU oracle 用小矩阵 exact SVD，HIP 生产候选采用有限步 power iteration/deflation（这是适配，须记录误差与时间）。`c=0` 为 per-window no-comp control，不称完整 LeapQuant；c=1/2/4 做 sensitivity。随机初始向量固定 seed 或确定性最大范数列，遇到 zero/singular fallback 为零补偿，不生成 NaN。每个 head 128×128 边界重建可逐 head/layer 处理，不分配 60 MiB 新矩阵给所有层同时使用；但如果多个 sequence 同步到 boundary，scratch grant 必须覆盖并发的最坏路径。旧 compensators 仅在新 boundary commit 后释放。

残差平滑：选择正且有限的 row scale C，`R'=C^{-1}R`；量化 R' 为 INT8 symmetric，保存 scale metadata，恢复时 `C*dequant(R')`。平滑参数需按论文 Eq.7 和实际官方实现校对，不能仅按常见 SmoothQuant 猜。候选 oracle 可用 row L2/absmax normalization，并设置合理 floor（记录）；这用于验证 `C^{-1}/C` 方向和零行行为，不证明原论文质量。注意若后续对每 row 独立 max scale 量化，某些 smoothing 可在数学上抵消（只有 FP scale 舍入区别）；因此必须按原方法选择 residual quant axis/granularity，做 smoothing on/off 消融，不能把两个冗余 scale 当创新。内存附录按每 head 128×2 B residual scales + 128×2 B smoothing scales 作为保守候选，不把其视为最终官方格式。初版用 FP32 scales/comp vectors/journal 的 oracle，确认数值后考虑 FP16 metadata。禁止降低卷积历史精度或用 quantized `past` 混入 delta residual。

### 8.3 窗口状态对象（拟）

```
WindowState = {
  seq_generation, layer_id, value_head_id,
  boundary_pos, committed_pos, tentative_count, window_size,
  residual_format, residual_codes, quant_scales, smoothing_scales,
  compensator_k[c][128], compensator_u[c][128],
  update_journal[W] = (alpha, k[128], u[128]),
  conv_history (FP32, owned separately),
  epoch, valid_event
}
```

`boundary_pos <= committed_pos <= boundary_pos+W-1` 在稳定状态成立，边界刷新中的 transient 可以等于 W。`tentative_count` 属 speculative transaction，不参与外部 checkpoint；只有 commit 的 prefix 写入 journal 的 committed region。状态 position 与上游“pos 为已读 token 数”的 convention 一致，明确 `S_t` 是读完 t 个 token 后。padding slots 不做 update，compensator 不占真实 pos。每个 layer 的 32 heads 各有 residual 及 journal，但 sequence 全部层的 window boundary 应依 token position 同步，不能某层按调用次数计步、另一层按 token 数。Prefill chunk 的 checkpoint callback 在各层经过某个 pos 时触发，故 per-layer snapshot 要能独立描述该时刻，而不是从最后层当前状态推全层。

### 8.4 计算与带宽的两条路径

参考路径 L0/L1：在 CPU/GPU 用 boundary + journal materialize `S_p`，按 native recurrence 读取/更新，然后验证 window semantics。允许保留完整 FP32 canonical mirror，用于确认每 token output；这不节省 VRAM 或带宽，不作为速度交付。它使回滚和 native pointer ABI 不在第一次数学移植中成为噪声。

优化路径 L2：不在每步 materialize 整个 S 到 VRAM。对 k_t/q_t 计算 `S_prevᵀ (α k)`、`S_tᵀ q`，分别由量化 residual matvec + compensator/journal dot+outer contributions 得出。scalar decay 可以先乘 `Γ` 对 input；对每个 rank-one `a bᵀ`, transpose 乘 x = b*(a·x)，避免完整矩阵写。对 K、Q 两次 matvec 复用 residual load 与 row scales（若同 kernel 内可行）。W 越大，每步读取 journal 和 dot 增多，commit frequency 降低，选择 W=8/16/32/64 用 profile 找 break-even。论文 16-token window 等结果不是此卡最佳的证明。

边界步骤：按 head tile 从 quant residual 读出并加全部 terms，FP32 materialization 至 bounded scratch；拟合 c rank-one，计算 residual/smoothing、INT8 编码；prepare new boundary bank；校验有限值/尺度；commit 后交换 handle，journal count 归零。每个 head 的 16K FP32 state 是 64 KiB，不能全部塞进单 workgroup LDS 而不考虑并行和其他 scratch；采用 row/column tile 和 staged reductions。gfx1030 没有 native FP8 tensor core，INT8 dot 优化同 §5.4，需要 Q/K input quantization 的独立精度门。先用 FP32 vector ALU，scale 和 residual decode 可融合，避免每 token 对整 state 写 D2D mirror，后续再测 `sdot4`。

### 8.5 必须解决的 upstream ABI：真实状态压缩的三层进度

上游 `Engine::state_` 是 contiguous float buffer，`Qwen35::Block::past` 与 `s` 用 pointer arithmetic 指向它。`seq_state(s,B.s)` 依赖偏移；`snap_` 按 `rec_n_` 步长。`Qwen35::save_layer` 在 layer 时点将 `(B.past-state_)` 偏移写到 `dst`，`Engine::save_state/load_state`、`read`、`window/keep`、`step/keep_step`、`bind/copy_seq` 都可能直接使用这段。不能把 `B.s` 指向 quant buffer 后让外层 memcpy 仍按 float 大小跑；不能只在 `gdn_step` 替换 kernel 就宣称压缩完整。

L0（数学）：影子状态 + native FP32 state，对照每 step，不改变输出。L1（语义）：新 window path 生成 output，保留 ABI-compatible mirror 和精确 sidecar representation；允许 graph off、特定测试档。外层读取镜像的时机必须 materialize 到正确位置，若每步仍写全 mirror则明确没有带宽收益。L2（带宽）：仅在需要 checkpoint/rollback 的 declared events materialize，GDN hot path 读 packed state/journal；ABI mirror 仍 allocate（保留容量），或者通过已验证的 engine lifetime provider 把 snapshot 读写定向到新状态 owner。每条实际直接读路径需要 callmap 证明没有 stale mirror。L3（容量）：只有找到并覆盖 state allocation、seq copy、snapshot sizing、card_state_bytes inline 调用、checkpoint compatibility 的完整上游边界，才能释放/缩小旧 FP32 state；如果不改上游无法完成，则采用明确的 product-side state lifecycle driver 或停在 L2，不绕过不可 seam 的 inline ABI。不能把 full mirror 的 allocation 改名成 scratch 继续计作 15 MiB。

对 GDN seam 的选点：优先 `Qwen35::gdn`（out-of-line）而非所有通用 `gdn_step` 全局函数，因为后者可能服务其他模型；但必须复刻/调用真实 projection、conv、output norm/lin 的顺序，保留 `rows_of_`、`snap_bits_`、`snap_at_`、`seq_state` 分支。`gdn_block_pass` 属 Clover 非因果 guess 模式，Sage 配置不需要，具名拒绝该模式。`gdn_step_seqs` 多 sequence path 需要为每行查 SeqKey，不能从 bound slot 继承其他 sequence 的 journal。DFlash2 的 existing recurrent rollback tests 是很有价值的测试模板，但不意味着新 packed state 自动兼容。

### 8.6 快照与窗口的交互

例如 W=16，边界在 pos=100，已提交 111，window 内 11 updates。上游 speculative 评估 4 个候选可跨到 115；若只接受 2，则 committed=113，journal truncate 到 13，boundary 不应提前量化。再评估 4 可能跨 116 boundary；prepare new boundary representation 可在 tentative 分支中计算，但若 accepted prefix 在 boundary 之前，必须丢弃 pending bank、恢复旧 residual/comp/journal 和卷积历史。如果 accepted prefix 跨过 boundary，使用该次已准备的 boundary 和 accepted suffix；不能将 accepted position 强行重新量化成新的 boundary，否则相对于无 speculate 的 trajectory 发生额外 rounding。对于 `keep_step` 每 sequence 的 1/2 rows 独立决定，两个 seq 可能落不同 window offset。

快照的语义必须区分「完整 FP32 materialized S」与「完整 LeapQuant representation」。后者包括 boundary quant residual、compensator、journal、window phase/pos、scale/format、conv history；只恢复 FP32 S 虽然即时输出相同，也可能在后续出现不同 quant schedule 与 rounding，不能称精确恢复。最小可接受的降级为从上一个已知 representation checkpoint 重放 token/tuples 并恢复原窗口边界；必须记录 replay cost 和 boundary identity。生产档以 transactional snapshot 的表示级一致为目标，尤其在 32K+ generation 中不每次 checkpoint 额外量化。host archive 只保存 committed 版本，不保存 rejected candidates。对于缓存未命中可 replay，但不能拿旧 native state bytes 伪装新 window representation。

### 8.7 LeapQuant 的独立验收

LQ0：float64 recurrence 与 unroll equivalence、compensator/smoothing reconstruction、scale rounding、zero state，测试 α=0/1/极小与 β=0/1。LQ1：用 native 真输入 capture 比较 FP32 reference，对 1/2/4/16/17/32/65/256 row chunk、每个 head 的 orientation，conv 与 gate 不变。LQ2：window-based no-comp/comp/smooth 消融，8bit，至少 64K teacher-forced state trajectory（可先按层 capture 后独立 replay，再整模型验证），与 FP32/naive8/per-window8 比 MSE、output error 和 logits。LQ3：speculative rollback、bind/copy/fork/snapshot/restore，短中长生成。LQ4：热路径 GPU bandwidth/latency；LQ5：若完整生命周期可适配，移除 full mirror 并测实际 allocation。目标 8 bit 近无损；6 bit 只研究，不默认。若原生 FP32 GDN 比本机新实现更快且容量不受限，保留 native 生产档（算法选择已定，发布必须以净收益为条件）。

## 9. 接线：以固定上游源码为依据，不以论文 API 为依据

### 9.1 已核对的源码入口

以下位置针对 `d62dfacbe185dfbb447e79c5fb1091ae189afc64`；行号是导航提示，符号签名、实际 ELF 和 callmap 才是接线依据。未逐一检查每条动态路径。P0 建立只读 source/symbol manifest，列出目标、调用者、设备路径、模式与对应验收；如上游指针改变，全部契约重新核对。

| 位置 | 当前职责 | 设计接入/风险 |
|---|---|---|
| `engine/src/poly/qwen35.cpp:72` `load_geometry` | 读取 H_Q/H_KV/d/rope/GDN 几何 | 复用核验结果，禁止硬编码层号 |
| `qwen35.cpp:134` `load_layer` | 区分 `B.gdn`、装入 q/k/v norm 及投影 | 确认实际 10 Full +30 GDN 映射 |
| `qwen35.cpp:180` `recurrent_floats` | `n_gdn*(3*conv_dim+v_heads*s_dim²)` | LeapQuant 镜像 ABI 的真实长度 |
| `qwen35.cpp:187` `alloc_caches` | `B.past/B.s` 及 attention rows 分配、`chunk_` | 唯一 KV owner；GDN 分配需组合而非第二个替换 |
| `qwen35.cpp:347` `assign_scratch` | 分配别名 scratch | 不在尚有读者时复用 q/k/v/score |
| `qwen35.cpp:472` `save_layer` | 逐层写 FP32 recurrent snapshot | LeapQuant per-layer position/sidecar 需对齐 |
| `qwen35.cpp:481` `card_row_bytes` | 单卡整 token 行宽 | SAW 固定宽度可桥接；Hachi 不可仅改 row_bytes |
| `qwen35.cpp:489,632` `save_card_rows/load_card_rows` | layer-major 导出/恢复范围 | 每层 stride 和 `from,count,first,n` 语义严格核对 |
| `qwen35.cpp:561,630` `sync_hot_ring/load_extra` | restore 后 ring 与 staging | resident-only 初版明确拒绝 ring；不假装兼容 |
| `qwen35.cpp:710` `gdn` | projection、conv、GDN、output lin | LeapQuant 主 seam 候选；多 seq/快照分支保留 |
| `qwen35.cpp:769` `gdn_block_pass` 附近 | 非因果 guess block | Sage 不需要，初版拒绝 |
| `qwen35.cpp:819` `attn_store` 附近 | projection、norm+RoPE、KV append | pre-RoPE capture + SAW encode + index build 同 owner |
| `qwen35.hpp:123–131` | `attn_block_pass/attn_rows/attn_run/attn_stream/attn_piece` | 真实 prefill、decode、row dispatch 及 unsupported 路径的 probe |
| `qwen35.hpp:59–95` `Block` | cache/state 指针及 host mirror | 不改变 ABI，不给未拥有指针写非法类型 |
| `engine.hpp:350–367` `window/keep` | 单序列猜测窗口、接受部分前缀 | Hachi/Leap 的 commit frontier |
| `engine.hpp:394–406` | `state_bytes, row_bytes, save_state/load_state` | inline sizes 及 native 持久格式约束 |
| `engine.hpp:445–473` | bind、step、keep_step、copy_seq | batch/序列生命周期、地址映射 |
| `engine.hpp:651–654` | `seq_state,seq_buf` | 不按 bound pointer 访问其他 slot |
| `engine.hpp:671` `card_state_bytes` | `state_n_*sizeof(float)+extra_bytes()` | 不能靠虚函数替换缩短 snapshot ABI |
| `engine.hpp:1085–1158` `Buf/Seq,state_,snap_,step_snap_` | 上游序列 buffer、图和 recurrent snapshot | 证明所有 consumers 再移除 mirror |
| `conversations.hpp:119–189` | checkpoint before/read marks/abort | mark 发生在各层经过指定位置时 |
| `conversations.hpp:226–289` | Saved header、native rows/state serialization | 固定 row byte 协议，禁止越界附加 tag |
| `conversations.hpp:591–609` | Saved header/大小校验 | 不检查全部算法/rope identity，必须另行隔离 |

### 9.2 现有 Turbo 的 11 个入口是资产，也是冲突表

`features/turboquant-kv/src/seams.cpp` 尾部已核对 `Engine::open`、`Qwen35::alloc_caches`、`attn_store`、`attn`、`attn_block_pass`、`attn_rows`、`card_row_bytes`、`save_card_rows`、`load_card_rows`、`load_extra`、`prefetch_layer`。代码在 `HERD_TQ_KV=none/unset` 时不装 seam；active 时要求 HIP、qwen35moe、head_dim=256、`--kv q8_0`、resident only，并替换自定义 cache 存储。新 `kv-runtime` 对应复用这些已经证明存在的 ABI 入口，而不是复制一份 Turbo 后再额外 patch；必要的更高层生命周期符号另行在 P0 查证。先针对已有 hook contract 做 adapter refactor（关闭/旧 Turbo 模式结果不变），再接算法。若新 owner 不需要某个 seam，就不装，但必须证明该 upstream path 不会错误读取自定义 layout。

| 接口组 | 旧 owner | 新 owner（目标） | 组合边界 |
|---|---|---|---|
| Engine open/lifetime | turboquant `open` | kv-runtime（含统一 profile 装配） | LeapQuant 不再二次 hook open；用显式 open message/独立已验证的生命周期入口 |
| Cache allocation | turboquant alloc_caches | kv-runtime | 负责保持 GDN native layout，向 leap 提供 explicit alloc phase；只有组合成完整 owner 后改变状态分配 |
| Store/attend/block/rows | turboquant 4 functions | kv-runtime | SAW、BFLA、Hachi 是 provider，不持有 Dobby trampoline |
| row_bytes/save/load | turboquant | kv-runtime + archive bridge | dense 固定行与 factor manifest 的不同 contract |
| load_extra/prefetch | turboquant resident no-op | kv-runtime | 仅 resident-only 可 no-op；有 ring 就须完整实现或拒绝 |
| RoPE kernels | yarn-rope | yarn-rope | kv-runtime 使用同一 RoPE identity；不抢占同一 norm/rope symbol |
| GDN state updates | upstream | leapquant | 单一 GDN adapter，cache allocation 通过统一端口协调 |
| expert trim/drop pages | resident-trim | resident-trim | 资源 planner 只借现有分配/退让机制，不接管 trim |
| spill allocation | stable-checkpoint | stable-checkpoint | 不扩大 allocator redirect |
| speculative capture/window hooks | dflash2 | 保持旧模块，首版新 stack 不组合 | 后续若需要，按 actual target address 检查冲突；native suffix lookup 仍需支持 |

新的 runtime selector 增加产品层 compatibility check（不修改 core 通用选择语法）；启动输出 `compiled, selected, dependency-closed, installed seam count, feature-specific active state, provider versions, model geometry, format IDs, reason for fallback/refusal`。当未选择新模块，不能有新代码路径影响原生 cache、graph、rope 或采样，即使模块编译入 binary。当前脚本通过 grep 判断一些已编译的模块，后续建议使用 core 的实际 manifest/report；若未有可查询 CLI，保留显式 profile 配置，避免 binary 字符串 grep 当作可靠模块清单。

### 9.3 接口勘探的验收工件

P0 产生 `docs/attention-stack/SEAMS.md`、`CALLMAP.md`、`abi-manifest.json`、`raw-baseline.jsonl`（拟文件）。每个 seam 记录 ELF symbol、签名、调用者路径、n/positions/bound/recording flags、实测 hits；没有可重定位符号即拒绝，不把 inline 方法当可替换。对只读上游用现有 build tooling 的 patchable function entry，遵守仓库既有 Dobby 工具；不为让测试过而放宽 fail-closed。验证加载前后 module states、anchors、no-op `HERD_MODULES=none`，将源提交和编译哈希写入 bench manifest。对于 `Engine::open` 是否能在完整 load 前形成可用 `Qwen35` geometry、销毁/重开是否有适配点、native `bind` 是否会重复 `alloc_caches`，以真实调用记录确认，不在方案中声称这些新 API 已可用。

---

## 10. 会话生命周期、事务、checkpoint 与跨格式兼容

### 10.1 统一 epoch 和状态机

每个 sequence 具有独立 `generation_id`、`committed_tokens`、`pending_begin/count`、`format_id`、`rope_identity`、`layout_epoch`。主状态为 `New → Admitted → Prefilling → DenseReady → Sealing → SealedReady → Decoding → Parked → Restoring → Decoding/Prefilling`，任意活动阶段可 `Cancelled/Poisoned → Released`。SAW-only/BFLA-only 跳过 Sealing；LeapQuant 具有每层子状态 `BoundaryStable → JournalOpen → BoundaryPreparing → BoundaryCommitted`。prefill 结束 seal 不是自动等价于用户 request 结束，状态与 session 生命周期区分。

| 转移 | 前置条件 | 提交效果 | 失败处理 |
|---|---|---|---|
| New→Admitted | 支持的模型/档、资源预算可用 | 建 SeqKey 与 cache plan | 无写拒绝 |
| Admitted→Prefilling | native scheduler 已绑定序列 | reserve rows/index capture | 取消即释放 tentative grant |
| Prefilling→DenseReady | 所有层完成 committed prompt，marks 一致 | 可直接 decode 或 seal | 回最后有效 mark 重放 |
| DenseReady→Sealing | 具备 raw SCB capture 与 workspace | build factors/EB/anchor/active in new owner | 原缓存仍有效；按档具名跳过 seal 或失败 |
| Sealing→SealedReady | audit 与 metadata 通过，GPU event done | atomic manifest publish | 不允许 partial publish |
| Decoding→Decoding | seq committed frontier，pending rows valid | keep accepted prefix，advance window/refresh | reject suffix，旧 state 不动 |
| Ready→Parked | immutable state/rows 与 host budget | snapshot，释放允许释放的 device buffers | 保存失败不覆盖上一个良好 snapshot |
| Parked→Restoring | identity、digest、shape、budget 全通过 | materialize/attach representation | miss/replay，不读错格式 |
| any→Cancelled | request 已取消 | stop at safe event fence，丢 pending | 不杀其他序列，不提前 free in-use memory |

不变量：`0≤committed≤reserved≤max_context`，pending 只属于当前 transaction；所有 active history id < logical frontier，K/V 与 token id 同 position；shared factors immutable；EB removed rows 永远不存在于 available list；SCB active 可失效重建但不改变持久 A/B；snapshot 不含 pending guesses；同一 row 只存在一个 authoritative representation，多重缓存只是派生镜像；只有一个 owner 释放 allocation；任何持久 cache identity 不一致都当 miss。`state_after(t)` 约定为读完 t 个 token 后的状态，attention row 的 absolute index 为 t-1，避免边界 off-by-one。

### 10.2 行 ABI 不是任意长度对象协议

已读 `Conversations` 结构 `Saved{row_bytes,state_bytes,tokens,prompt,marks,piece_rows}`，native `save_rows(first,n, dst)` 预留恰好 `n*row_bytes`，逐层按范围拷贝；`state_bytes` 也固定。现有三种 Turbo row width 不同，native Saved 比较宽度足以阻止那三种互相误读；但同宽不同旋转、不同 rank/anchor/rope 或不同算法就不够。不能在 payload 尾塞额外 header，已有交接明确会导致截断或越界。Hachi factor 的 A 随 N 增长、B 是段级固定，EB 有 holes、active 也不是每 token 固定 row；**不可把 factor data 用假 row_bytes 硬塞进原协议**。LeapQuant 则是 representation 级 checkpoint，不能只写 FP32 residual reconstruction 就声称回到同一 window state。

按交付顺序采用三个明确等级：

- A：SAW fixed-row ABI 桥接。`card_row_bytes = 10*520`，每层 K/V codes/scales 的磁盘排列显式记录；原生逐层保存/加载范围语义可保留。即便宽度不同，也使用隔离的 cache directory/session namespace（与 rope/model/profile 绑定）；在 v1 不允许跨不同 SAW variants 复用。
- B：Hachi/Leap 研究档。使用显式的 no-persistent-cache/no-prefix-reuse 或受控 replay policy；在实际产品/前端找到并证明对应 flag 和 callmap，不能仅猜 `--prompt-cache 0` 足够（conversation end mark、内部 window snapshots 仍可能存在）。若 native 仍调用 row/state save/load，提供明确的 bounded materialized compatibility bridge（SAW rows + FP32 canonical state）仅用于当次还原，或者在不支持的路径启动时拒绝。对于已经被 EB 永久删除的数据无法导出完整历史，不能用零行伪造；必须 replay 或真正接管 archive 入口。
- C：完整 representation archive。外层产品 driver / adapter 明确拥有可变长 schema 与 metadata，保存 SCB/EB/anchor、tail、active refresh state、GDN representation。保持用户可观察的 session/restore 功能，但不复用旧 `Saved` payload 冒充兼容。因为 `Conversations` 有模板/inline 路径，这一方案需要 P0/P3/P4 实证存在可用产品边界；若无法在上游不改条件下接线，生产档停在支持的 subset 或回放，不宣称 full prefix caching 交付。

### 10.3 Archive V1（拟独立格式）

规范设计：magic `HERDKV1\0`，显式 little-endian；`schema_major/minor`, `header_len`, `total_len`, `section_count`，固定上限；header 包含 model SHA256、tokenizer SHA256、geometry hash、upstream commit、cache layout hash、rope profile hash、algorithm/version/profile hash、routing calibration hash、sequence prefix token hash、token count、committed epoch、segment manifest。hash 不用于掩盖权限：仅用于完整性/身份，不让任意输入路径直接打开；本地持久文件为私有用户访问。

Sections 采用 type+flags+offset+length+checksum，按 offset 无重叠、len 经过 checked multiplication/addition；每种 type 的最大 shape、必要性与 codec 明确定义。Suggested types：Tokens、DenseRows、FactorA_K、FactorB_K、FactorA_V、FactorB_V、EBIds、EBRows、AnchorRows、TailRows、ActiveIds/RefreshEpoch、GdnBoundaryResidual、GdnScales、GdnCompensators、GdnJournal、GdnConvPast、SamplingContext（仅当已有接口需要）、StateCheckpointManifest。Active data 可选择保存 ids 并重建（若重建数值确定）；若旧 bank 是同表示模型 output 的一部分，恢复后必须重建相同 active set/epoch，而不是对当前不存在的 Q 重新排序。Archive 不保存 device pointers、C++ struct 原始 dump 或 graph handles。旧 format major 未识别即 miss；minor 新字段只能是明确 optional，未知 required 拒绝。读取前校验完整 header/digest、模型与位置、dimension、counts、duplicate id、NaN scale；先 reserve，再读 section，全部验证后原子提交。

写入：snapshot immutable version；按 section serialize bounded host buffer（不构造整个 N 的巨大临时副本）；在同目录写 temp、fsync/rename（具体 durability 按使用要求验证）；失败保留旧 file；在 GPU stream 完成 event 后才复制。恢复不得泄露其他 session 的数据；共享前缀缓存以用户/模型/rope/profile/prefix identity 为边界。对于 host 内存存储，同样执行 header 和 generation 检查，不只保护磁盘。

### 10.4 Native speculative lookup 与 rollback

Sage 权重无 MTP，仓库 native suffix lookup 是已证明有效的轻量预测。P0 记录 `--lookup`、window 和实际 accepted rows；P1 需要支持单序列 `window/keep` 与 BGEN path（即使无 MTP），不能简单关闭 lookup 提速。DFlash2 首版不组合，它的 rollback test 用于发现 upstream snapshot contract。每次 speculative call 建 pending transaction 保存 committed frontier，append candidate rows 到可覆盖但未发布的 ranges。接受 k 个就只 publish prefix；后续 row bytes 可保留物理残留但 logical validity 必须截断，index aggregate、anchor/active refresh、factor capture、tail ring 与 GDN journal 都必须回到 k 对应状态。不能因 GPU buffer 尚有非零值而误认为 token 可见。

当 refresh/seal/window boundary 在猜测中跨过：把新 bank 绑定 tentative generation；拒绝前缀不跨 boundary 时直接 discard；部分接受跨 boundary 保留接受阶段的 representation，丢后续。对于不同 sequence 的 `keep_step`，按 per-seq count 处理而不是取 max。若 upstream 某模式要求 native float snapshots，先 materialize accepted position 并保证 Leap representation 同步；在覆盖前记录正确 boundary/comp/journal handle。测试 oracle：与完全不 speculate、相同 token replay 在 representation/position 输出上对齐（允许明确浮点 kernel rounding 差异），而不是只比较第一个输出。所有被拒候选不消耗 Hachi refresh counter 与 Leap W counter。

### 10.5 Graph capture 与异步资源

默认 graphs 在 native 中有效；实验可以 `graphs off`（实际 flag 由 P0 核对）定位语义，不代表最终生产允许一直关闭。图捕获固定 kernel 参数/addresses，device `at_` 决定 replay position。任何按 context 变化的 list length、rank、bank、window phase 通过 device-side checked descriptor 或 graph class key 绑定；graph key 至少包含 shape、provider format、phase/boundary class、physical buffer generation、layout epoch compatibility（不能每 token 都重捕获）。动态地址变更时先 invalidate 对应 graph、等待其最后使用 event、再释放旧 buffer。`bind()` 的 per-seq graph ownership 不能通过全局 current bank 推断。初版 BFLA host top-k、Hachi seal 与 refresh、Leap boundary commit 可在未 capture 的安全边界执行；hot decode 保持图内稳定 descriptor。每个 cross-stream dependency 用 HIP event，并在 profiler 中确认没有无意 per-layer `hipStreamSynchronize`。对 OOM/error 要同步检查异步状态，不默默继续。

---

## 11. 显存规划：不让压缩前峰值吞掉专家驻留

### 11.1 用实际资源对象，而不是一个静态 `max_context`

引擎已支持专家缓存和 dynamic VRAM management。新增组件必须向统一 planner 提交 `ResourceRequest{phase,seq,bytes,alignment,device/host,life,priority,hard/soft}`。`hard` 是当前 token 正确运行的最低内存；`soft` 是可延迟的优化工作（factorize scratch、prefetch、active double bank 的第二个副本等）。优先保留运行正确所需 kernel/scratch/state、已承诺 sequence 的 authoritative rows、native expert working set；可释放派生 active bank（重新构造）、冷 index、完成的 raw spool 与未使用 scratch。不能驱逐 authoritative SCB factor 或 EB rows 以腾空间后继续当原 profile；改变 representation 需新的事务与显式 policy。

动态 expert owner 已在上游，不能新建一套重复的 eviction 队列。新增 allocation 用 upstream 已验证的 `kv_alloc/seq_alloc` 或可计入实际 budget 的显式 arena；sidecar allocations 不可逃过 `mind_vram()`/budget metrics。P0 需核对 HIP backend lazy page allocation、`kv_grow`、expert slots 和 `other_rows()` 如何计数。若直接 `hipMalloc` 不纳入上游账本，会把请求增长时的压力变成 OOM；应通过 adapter 预先 reserve、实测 admission/退让，必要时选择较低 context。内存计量按单卡总值和引擎内 owner 分项，若两者差额过大先定位驱动/graph/碎片，不把差额自动归为「免费缓存」。

### 11.2 资源生命周期分相位

| 相位 | 长期对象 | 临时对象 | 重点验收 |
|---|---|---|---|
| Load | 权重、expert slots、native runtime、几份 seq state、少量初始 KV pages | weight transfer、graph warm-up | 不能把未来 KV bytes 提前全算为已经驻留 |
| Prefill append | 全逻辑 KV（native/SAW/host cold）、GDN、index | projection buffers、tile scratch、SCB capture staging | peak 与 lazy growth；不能提前 seal 丢未来 query 需要的 rows |
| Seal | old dense authoritative cache、capture | randomized factor workspace、new A/B、new EB/anchor/active | 最坏同时存活；OOM 以前拒绝 |
| Decode steady | factors、EB、anchor、active、tail、packed GDN | split softmax partials、short append | 记录实际 active traffic 与专家命中 |
| Refresh/Leap commit | 旧 bank/state | 新 bank/state、scratch、journal | spike 和 P95/P99；延迟 publication |
| Snapshot/park | immutable committed state | host spill buffer、device staging | 63 MiB allocator 历史阻塞回归；host RAM 水位 |
| Restore/edit | archive 或原始 tokens | decode/reconstruct/replay staging | identity/miss/replay、资源准入 |

设计建议 512K 首次 prefill 采用**受控权重弹性**（复用 native expert slots 机制）或经证实的 host cold cache；不是为了“全驻留”强行 overcommit。Hachi 释放 old cache 后再让专家回驻，记录重新装载时间，必须纳入端到端。RX 6800 + Xeon 的 PCIe/host RAM 真实速度未知；仓库已记录 CPU 规格，但 RAM capacity、带宽和 PCIe link negotiated speed 需读取实际环境，不能在设计中凭空给出 64 GB RAM 或 PCIe4 x16 的承诺。对于 512K raw capture 可能需要数 GiB host 临时存储，若 host `MemAvailable`/cgroup limit 不足则拒绝或缩小上下文；不能通过 swap 或无限 pinned RAM 藏 OOM。

### 11.3 决策器的预算与回收逻辑

先用保守 `M_budget=reported free - reserve_floor - external_headroom`（不得负溢出），按相位作 reservation。逻辑上可用的 `max_context` 与已提交/已预留的具体页面不同。优先给双流各自实际使用量而不是假定两个都同时 512K；admission 接收 `expected_prompt_tokens + max_new_tokens`，考虑 `batch+1` 的额外已分配序列状态与 scratch。不能用平均请求估算最坏 OOM。若超预算：1) 去掉未启动的优化工作，2) 回收安全的派生对象，3) 通过 native expert/cache planner 的受支持退让，4) 选择事先验收的 host/profile 路径，5) 具名拒绝请求。每步记录资源变化与理由。不能在运行中默默降低 rank、bit、κ 或精度以符合 budget。

`reserve_floor=512 MiB` 是当前配置的事实，不是对所有新算法固定最优；P0/P3 测 512/768/1024 MiB，报告 expert slots、峰值与 graph fallback。对 13.822 GiB 文件参考，若全权重驻留，其他 768 MiB、GDN 约 63 MiB，则只剩约 1.37 GiB 的 KV/额外 scratch 空间，且未计临时大因子；SAW 256K 理论上边缘，512K 明显超。附录 A/C 给出不同长度、状态、overhead 的精确 payload 筛选。实际 upstream lazy allocation/weight packing 可能不同，以 GPU 测量为准。

### 11.4 资源计数接口

每次 `READY`、prefill 10% milestones、seal enter/commit、refresh boundary、snapshot/restore、请求完成记录：engine/seq id hash（不记录 prompt）；weight_resident_bytes/expert_slots_total/active/hit/miss/load/eviction；kv_reserved/physical/committed per format；factor/capture/anchor/active/tail/index bytes；GDN residual/comp/journal/conv/mirror/snapshot bytes；scratch/grants/graphs/host pinned/spill；device total/free/used；max and delta. `max-context` 与实际 token counts、seq counts 分开。每项标单位。GPU `mem_info_vram_used` 对照 allocator ledger。对早期 `turboquant` 只省 8 slots 的历史，单独记录新配置在 READY 与 25/50/75/100% prompt 时槽数及传输；若仍全驻留，没有额外槽可增，收益应体现为更长 context 或更少峰值/搬运，而非宣称「多出专家」。

---

## 12. HIP/gfx1030：算子实现与验证顺序

### 12.1 可移植核优先

遵循已有 HIP backend、GPU abstraction、stream 与 CMake conventions；不移植 SGLang/vLLM/FlashAttention CUDA 大依赖。代码采用清晰的单位和接口，参考 kernel/CPU oracle 与 fast kernel 分离。HIP 编译 target gfx1030，检查 wave32、LDS limit、max threads per block、VGPR/SGPR 与实际 binary ISA。不预设矩阵 core。`sdot4` 是候选能力（packed signed INT8 dot）；真实指令、数据 packing、accumulator overflow、Q quantization 需验证。不引入新架构 FP8/FP4 原生指令。

| Kernel（拟） | 最小职责 | 输入/输出 | 正确性对照 | 主要瓶颈 |
|---|---|---|---|---|
| saw_rotate_quant_k/v | WHT + scale + pack | FP32 rows → codes/scales | float64/float32 exact format oracle | load/store、wave shuffle、max |
| saw_decode_tile | 单次 tile unpack | packed rows → FP16/F32 tile | codec row test | memory/coalescing、ALU |
| saw_score/value | dense score & value | Q + K/V spans → partial | same-representation dense oracle | repeated unpack/GQA reuse |
| attn_split_merge | online softmax combine | partial records → output | extreme scores/empty split | reduction、LDS |
| bfla_build_index | block compact features | post-RoPE K → block index | verified reference feature | incremental update |
| bfla_rank_select | top-k + mandatory | tile features/visible → ids | deterministic CPU sort | top-k、scratch、dispatch |
| bfla_sparse_tile | selected block attention | lists, Q/K/V → partial | full-support equivalence | scalar vs GEMM efficiency |
| hachi_capture/gather | selected physical heads | norm-K/V → aligned spool | layer/head/position oracle | device-host transfer |
| hachi_factor_tile | range-finder/GEMM | slab, Ω → Y/Z | exact small SVD | FP32 math/IO/workspace |
| hachi_anchor_score | mean Q affinity | anchor K/Q → ranks | CPU stable ordering | full anchor scan |
| hachi_reconstruct | selected A×B + RoPE | factors/ids → active bank | dense AB then rope | GEMM, layout |
| leap_readout | residual + rank-one terms | Q/K/α/β/v + state → u/o | materialized recurrence | memory bandwidth |
| leap_boundary | materialize + compensator | window state → new boundary | CPU fit/reconstruction | periodic burst |
| leap_quant_residual | smooth/scale/pack | residual → INT8/meta | signed code oracle | reductions/rounding |

各 kernel 的 launch config 与 numeric mode 由 typed descriptor 决定，不用一堆未受约束的全局宏切换 cache layout。先使用相同 schedule/math 建 correctness，再在 profiler 中找真正瓶颈。快路径必须有 `hits` 或 counter 可证；dead test-only kernel 变快不算交付。仓库中 `attention.hip` 的一些旧 kernel 只在 tests 执行，生产路径是 `attention_overhaul.hip`；参照 D12 callmap，而不是猜文件名。

### 12.2 Workgroup、向量访问与边界

WHT16 在 wave32 内可处理两个 16-lane groups；用 shuffles 时明确 subgroup width，不能借另一个 group 的值。D256 对 32 lanes 每 lane 8 channels，便于 contiguous loads 与 4-bit packed u32 读取；保证最后 unaligned address 有合法 scalar fallback。Scale 先广播，减少每 element 重读。GQA group 8 的复用按 workload 测：prefill 多 rows 有更多 CTAs，decode 单 row 可能 underoccupancy，split keys 提供并行；不以更高理论复用率牺牲 occupancy。将 `positions` 和 `valid_count` 放在 compact descriptors，block indices 统一逻辑/物理映射；所有尾部（N=127/128/129，4095/4096/4097，recorded at 不等于 host）都测 guard zones。LDS barrier 只在所有 workgroup lanes 都会到达的路径使用，不在 divergent lane branch 内调用。CPU/GPU fallback 必须在同一个 format/domain 上正确工作。

数值：FP32 accum softmax、exp/max/log sum；固定 `NaN` policy；-∞ mask 的空 split；scale round-to-nearest-even；INT32 dot 上界（256×127×7=227584，远小于 2^31，但多个 tiles 的累加若改变范围需重新算）；partial merge 不能重复除 l；不使用 fast-math 改变 norm、softmax 稳定性，除非逐项验收。测试以 reference 的真实 rounding mode 对齐（FP16 scales、packed codes），量化误差与算子实现误差分开。

### 12.3 Prefill 的真实 break-even 与 profile

先测 native and candidate 相同 geometry、相同 expert residency 的 kernel trace；将 `T_nonattention`、`T_attention`、`T_index`、`T_quantize`、`T_dequantize`、`T_copy`、`T_factorization` 分开。对每 `max_context` 档，统计 upstream chunk/n actual histogram、#dispatch、graph captures、kernel time、workspace；历史 512 MiB score_ 提升伤害专家槽，不能再用扩大缓冲作默认解。BFLA 若没有 WMMA，算子 tile 减少 pair 数必须超过 per-pair ALU 代价，附录 D 给出模型。SAW 预解包 tile 如果写全 prompt FP16 twin，会抵消容量，要求 bounded `tile_rows*heads*dim*bytes`。Hachi factor 的 dense math 如果 GPU solver 性能不足，先计算数据搬运和实际 roofline，再决定 host/out-of-core；不进行无证据的全局重写。

### 12.4 图、同步与内存工具

Debug 构建保留 host reference、error checks、device asserts/guard regions（适用时）；Release 不保留每 token 全量 host dumps。`rocprofv3 --kernel-trace --stats` 使用已授权真机环境、正常退出 `QUIT` 让 profiler flush（历史 SIGTERM 丢记录）；实际 PMC 可用性由硬件确认。记录 kernel name、launch count、total/median time、bytes（若可用）、VGPR/LDS、occupancy estimates。对 scalar ALU、SALU stalls、DRAM BW 采用硬件数据归因，不因时间变化就猜瓶颈。CUDA-specific env（STRATA_FATTN/FDEC/GDN_MMA）在仓库 HIP 路径已判定无效，不能将它们当新方案调优开关。

---

## 13. 质量预算与因果归因

### 13.1 以同一模型为对照

基线 A：固定 GGUF/原生 Q8_0 KV/FP32 GDN/原生 RoPE/同一 sampling。基线 B：当前实际生产 profile（Turbo4K3V + YaRN 等选择，精确记录）。对 256K 以内，native RoPE 与 YaRN 都可能改变输出；对 512K，YaRN factor2 是实验性扩展，必须对同样 YaRN 的 native/Q8 或可行的 replay baseline 比较。不要用原始 FP16 未量化 model 作为唯一对照；权重量化本身已改变 logits。若 native 512K OOM 或太慢，记录不可运行原因并使用可运行的受控 reference（例如 host/offload，同数学），不把缺失基线视为胜利。

质量分四层：格式一致（codes/scales/math）、kernel 一致（同表示 full support）、teacher-forced model logits（隔离级联）、实际自由生成任务。Hachi/BFLA 的 approximation 与 SAW/Leap 的 quantization 不是同一误差类型；不能给每模块单独通过 0.01 KL 后推断 combined 必过。全组合要用相同 tokens 做对照，带真实长生成和跨轮任务。建议保留全词表 KL `D_KL(P_native || P_candidate)`，稳定 logsumexp（float64 oracle），top-1 match、top-k overlap、rank of expected token、NLL delta；按 task、context、position、window/refresh boundary、layer 诊断。只报 mean 隐藏 worst cases，至少 p50/p95/p99/max 和每类样本量。

### 13.2 不以文本逐字相同要求有损模式，但禁止模型退化

关闭所有新模块必须与官方未补丁同路径逐位一致（在同编译/环境/采样条件下）。开启有损模式，自由生成首 token 分叉可能是正常；不能用「任何分叉都失败」把近似方法锁死，也不能把无关任务上的高分掩盖复读。仓库已有 period-55 退化和 copy drafter 虚高吞吐案例。每个生成记录 `uniq`、最长重复段、best period/match、结束原因、生成长度、accepted proposals、输出任务判分；与同 prompts 的 baseline 分布比较。周期重复在一些代码/格式输出是合理的，判据要结合任务参考、loop length 和基线，不能一刀切 unique 低即失败；真实非预期长 loop 作为 release blocker。

Teacher-forced prompts 不用任意 token ids，不用生成器自己的退化输出作为唯一输入。采用固定文本、离线 tokenizer 验证、真实 chat template，固定 position。既有 9/10 sample gate 的统计能力不足（9/9 并不证明真实 top1≥95%）；扩展至少每重要 context class 100+ 位置，合计≥2000，按任务分层、避免只在同一前缀取相邻 token。仓库阈值 mean KL≤0.01/max≤0.1/top1≥0.95 作为初始技术门，不宣称统计保证；用 bootstrap/per-prompt 聚合报告置信区间。P0 先测 native repeat variability；若 FP32 reference 与 Q8 baseline 本身不同，记录两级差异，不偷偷改门槛。

### 13.3 针对算法的可解释质量实验

SAW：K-only vs K+V rotate、b=16/32/64、FP16/FP32 scale、grouped scale、Q FP32 vs experimental Q INT8；观察每 head cosine, max error, SQNR、attention score、output。BFLA：full-support kernel vs dense same codec，ratio sweep、index precision、tail protection、mandatory、retained mass；观察 query tile sharing 的质量（一个 Q head 的重要块被均值淹没）。Hachi：SCB routing random/all/control vs calibrated、rK/rV、κ_E/κ_A、anchor 1/2、refresh I、same-step/lagged（可实现时）、one-shot vs segmented（独立），谱/anchor ranking/answer-span retained。Leap：FP32/native、per-token INT8、per-window no-comp、comp、smooth，W/c/dtype；看 state MSE 随 1/8/16/32/64K updates 的曲线、boundary spike、rollback parity。组合：SAW+BFLA、SAW+Hachi、BFLA+Hachi、Leap independent、四者与可选 YaRN；每步只改变一项，找到 first divergence source。

当质量跌破门：先查实现错误（错误 domain、位置、scale、GQA 映射、rejected suffix、state phase）；再查 approximation（rank/κ/retained mass）。只有确定实现正确才调参数。若调大 rank/κ/精度使资源不符，不藏掉失败；回到通过的 profile 并说明限制。每个算法保留高精度 control 能直接缩小归因区间，防止重复仓库中早期误把 launch/barrier 当热点的经验。

---

## 14. 配置与操作界面

### 14.1 产品配置：明确而可重复

当前配置/launcher 保持原状直到发布。新建研究配置 `configs/strata-sage-a1p5-attention-v1.json`（拟），不用覆盖当前服务，不把用户环境中 `HERD_TQ_KV`、`HERD_YARN_FACTOR` 等残留作为默认。实际 `--kv` 原生 parser 仅接受已有值，新 layout 由新模块显式 profile 控制，仍以 `--kv q8_0` 作 ABI compatibility 启动门（若选择的 adapter 需要）。用户传 `--kv q4_0` 与新 packed layout owner 冲突时具名拒绝。禁止新增无解释 CLI flag 传给未修改 upstream。

建议由产品 launcher 将一个经过 schema 校验的 profile 文件转换成明确 feature selection/environment；仅示例，不是现在就能运行的命令：

```json
{
  "schema": 1,
  "name": "sage-rdna2-p1-saw-reference",
  "geometry": "sage-a1p5-qwen35moe-40l-10a-30g-d256-gqa8",
  "features": ["kv-runtime", "saw-int4"],
  "kv": {"base_flag":"q8_0", "codec":"saw-s4h16-f16-v1", "rotate_k":true,"rotate_v":false},
  "bfla": {"enabled":false},
  "hachi": {"enabled":false},
  "leap": {"enabled":false},
  "rope": {"mode":"native","original_context":262144},
  "cache": {"archive":"isolated-saw-v1","allow_cross_profile":false},
  "limits": {"max_context":65536,"batch_arg":2,"vram_reserve_mib":768},
  "diagnostics": {"collect_resource_ledger":true,"dump_user_tokens":false}
}
```

完整 stack 的候选研究配置不直接上线：`features=kv-runtime,saw-int4,bfla-v2,hachiware,leapquant`；`max_context=131072` 起，`batch_arg=2`；BFLA block128/tile16/index32 FP16、ρ sensitivity 0.125–0.5，Kmin/Kmax 待核对；Hachi calibration file required，M/ranks/κ 由验收 profile 决定；Leap W=16,c=2,8bit,FP32 conv，capacity_mode=mirror/reference 初期；native RoPE；archive=explicit replay until full lifecycle verified。YaRN 512K 另一个命名 profile，禁止与 native window 的 cached prefix 混用。字段名称、值域和默认都是设计提案，尚未写入仓库。

### 14.2 模式冲突表

| 配置组合 | 初期政策 | 原因 |
|---|---|---|
| none / native | 支持 | 必须 bit-identical |
| turboquant-kv only + historical profile | 过渡支持 | 保留当前部署与 rollback |
| kv-runtime + SAW | 支持目标 P1 | 独立 dense codec |
| kv-runtime + BFLA + native Q8 | 支持目标 P2 | 单独稀疏归因 |
| kv-runtime + SAW + BFLA | 支持目标 P2/P3 | 同 reader/domain 契约 |
| kv-runtime + Hachi + Q8/SAW | 支持目标 P3 | 需要校准、seal、restore policy |
| Leap only | 支持目标 P4 | 独立 GDN baseline |
| all four | 支持目标 P5 | 所有合并验收通过 |
| turboquant-kv + kv-runtime | 拒绝 | 双写 owner/同 seam |
| new stack + dflash2 | 拒绝初版 | speculative lifecycle/target ownership 未验证 |
| resident ring (`kv_resident`<max_ctx) + new layout | 拒绝初版 | host mirror staging 尚未适配 |
| YaRN + new stack | 研究至 P6 | positions/identity/512K 峰值独立验收 |
| Clover/noncausal guess block 或 image | 拒绝 | 模型和语义不在范围 |
| unknown format/version/geometry | 拒绝 | 不能 fallback 成错误 dtype |

编译了模块不代表选中；选中不代表某个 workload 真走快路径（必须有 hits）。所有退回 native 或 dense 的行为必须在 profile 文档中允许并报告 reason，不用默默 `getenv` 或空 hook 冒充。错误信息包括模块、profile、所需约束和实际值；不要泄露完整用户输入或缓存内容。

### 14.3 运行与回退

使用当前 repo 的构建参数作为模板，新的 target/name 尚未存在，实际实施先增 CMake declarations。保留 `build-native`、`build-turbo` 和独立 `build-attention-v1`，不要覆盖唯一可用产物。运行前确认正确 GPU、编译 arch、GGUF hash、tokenizer、模块 report、显存 baseline、无并行 benchmark 干扰。新服务在独立 local port/进程做验收，停止由操作者控制的测试进程才释放资源，不用粗暴全局 kill。回退通过明确旧 config + 旧 binary + 旧 module selection + 旧 archive namespace 完成，不读新 factor cache；可能需要 replay 原始 prompts。数据与原代码变更分开审查；不要把本机绝对路径、账号名、秘密配置当可移植默认。

---

## 15. TDD 与验收：先写失败样本，再写实现

### 15.1 测试层级

L0 CPU pure tests（无需 HIP/上游）：format、geometry、checked arithmetic、causal support、SVD oracle、recurrence、epoch/state machine。L1 HIP micro tests：同输入 CPU/GPU 差分，recorded at、guard memory、batch stride、异步生命周期。L2 actual upstream integration：pinned symbol/hits、zero-patch、session save/load、BGEN/rollback、graph parity。L3 real model teacher-forced 与生成质量；L4 performance/resource/long load；L5 service correctness、跨轮、cancel、压力、回退。每个 feature 各层有自己的测试 target 和 fixture，`herd_add_test`/`ctest -R herd` 与 `tools/verify_modules.py` 保留；新 tests 明确 CPU-only/HIP/model-required，skip 必须记录原因，不算 pass。

新增 test 先写最小失败向量（例如 SAW -7 nibble、BFLA future key、Hachi row id 不是 rank order、Leap rejected boundary）。确认能揭露错误（有意 mutation 在本地测试 harness 内）后实现；再加入与真实 source contract 相关的边界。不要为了测试数量穷举无意义组合；附录的矩阵为登记册，P0 先选择 critical cases/边界、其余并行离线执行或按风险抽样。各实现一项通过就能独立交付/关闭，不能等四模块完工才跑第一条真实 prompt。

### 15.2 验收指标与建议门

| 范围 | 最低门（设计建议，待基线校准） | 必须附的证据 |
|---|---|---|
| source integrity | 上游 worktree clean，gitlink 未动 | diff/status + pinned commits |
| module off | 零补丁同形同输入 logits/输出 bit-identical | compiled vs uncompiled/native |
| format/kernel | codes/indices/shape exact；浮点按 oracle 容差 | CPU/GPU、guard、recorded、batch |
| full-support attention | same-representation dense/sparse 在预设误差内 | fixed Q/K/V、causal mask、extreme scores |
| rollback | accepted prefix 与无拒绝 replay 等价，invalid suffix 不可见 | per-seq epoch/window/active/conv/factor ids |
| teacher-forced | 仓库初始门 mean KL≤0.01、max≤0.1、top1≥0.95，分层样本足够 | 全词表 logits，按 task/context 报分位 |
| long retrieval/reasoning | 每任务非劣于约定容差，建议先以 absolute score ≤2pp 损失作目标并按 baseline 波动修正 | RULER/NIAH、多轮 QA/变量跟踪、数学/代码、长生成 |
| generation degeneration | 非预期循环/异常截断为 blocker | uniq/period、文本任务判分、draft acceptance |
| short perf | 单流/双流完整 512×511 intervals，≥现行候选 0.95×，P95 不显著恶化 | paired runs、真实 tokenizer、expert slot/hits |
| long perf | 64/128/256K 各档不回归；BFLA 128K TTFT 改善≥15% 目标；组合需净收益 | full TTFT/TPOT/peak，分相位含 seal/refresh |
| full capacity | 262144-8 prompt+8 成功；262144-512+512；512K 档同理独立 | 不超 VRAM/RAM、无静默缩水/截断 |
| service | cold/warm、2 BGEN、cancel/edit/restart/restore | stdout protocol、health、per-seq consistency |

0.95 或 15% 都是设计目标，不是用户已批准的绝对门，也不是统计显著性替代；P0 固定 native 与当前生产分布后可公开调整，以真实任务非劣与容量目标决定，不能看结果后悄悄放宽。短上下文性能优先守住现有 native suffix drafter；若 speculative 模式提高吞吐但降低质量，判定失败。

### 15.3 Benchmark 协议（真实模型）

固定 manifest：root/upstream/feature commit、binary SHA256、GGUF SHA256、tokenizer、toolchain/driver/GPU、CPU/RAM/PCIe、clock/power/temperature、env modules/profile、context/batch/lookup/graphs/prompt batch/reserve、warm/cold、expert slots、run id。真实文本经 tokenizer，精确 token counts；测试 512-output 单流、双 `BGEN` 各512（真实并行）、长 prompt 8K/32K/64K/128K/262K/524K、长生成 8K/32K/64K 或相应上下文余量。任何请求 `prompt+max_new<=max_context`，生产 API 不因配置名高而可超长。用 `GEN` 对单流，双流必须使用 `BGEN` 并按 `BT slot` 归属；`BADM` 是输出不是输入。记录每个 token arrival timestamp（monotonic）、每个 request admission/TTFT/finish；decode throughput=(tokens-1)/(last-first)，p50/p95 用全部间隔；双流合计真实 wall，不把两条串行相加冒充并发。SSE/行协议的 buffering 会造成间隔双峰，保留 engine event 与外部 token arrival 两套口径，不剪前几秒。

同一 binary 若支持开关，随机化/交错 A/B 次序，最少三 paired rounds，资源独占、温度稳定，区分冷启动与 warm request。不比较不同 expert residency 的数字而不报告。长 context 满载一次很贵，先通过短中档再运行 long gates，长档时间超限记录实际进度/exit reason，不宣称完成。对吞吐，给 paired ratio 中位数与范围/CI；对 TTFT 包含 admission、prefix replay、factor seal、IO、refresh initial，列各阶段；对生成质量做 teacher-forced 和 free-run，固定 seeds 或 deterministic temperature=0 比较。避免 synthetic token ids、重复 prompt 导致 router 塌缩/lookup 命中虚高，使用多领域真实文本及非重复长数据。

### 15.4 可观测性与测试资料的所有权

沿用 `tools/bench_modules.py`、`tools/verify_modules.py`、已有 `herd-sage-logits`/`compare_logits.py` 等工具作为可审查资产，检查其历史参数与当前源码（不要假定现成脚本支持新 profile）；新增统一 manifest/CSV 输出，raw logs 按 run id 存储。`MEASUREMENTS.md`/`VERIFICATION.md` 记录真实执行结果、commit、未测项、负结果、回滚原因，不能将计划表标 PASS。诊断数据仅保存必要的 synthetic/许可测试文本及 logits/统计；生产用户输入默认不落盘到 bench。真实环境 GPU 与模型不在本次会话运行容器，本文件附录 oracle 只执行小型 CPU 数学检查。

---

## 16. 实施工作包：每一阶段均有可交付与止损点

### 16.1 P0 — 固化基线与探针

入口：仓库现状、四算法选择已明确。产物：source+ABI manifest、真实 geometry dump、当前 config/launcher 差异说明、native Q8/FP32 和当前 Turbo4K3V/YaRN benchmark 对照、model/tokenizer checksums、HIP device capabilities、callmap、resource ledger。先确认 262K 与 512K 的实际可运行 profile（当前配置 512K 不代表已测），记录 host memory/PCIe。读取完整 AGENTS、相关 skills、MEASUREMENTS 和 DFlash2 contract；不要机械重跑历史已否定的死开关。若 P0 发现实际 repo 已更新，更新证据版本，不在漂移上盲写。

验收：native module-off bit parity，existing tests 不回归；明确 `HERD_FEATURES`/`HERD_MODULES`、GPU/权限、model hash 与实际 per-seq capacity。No-op module 不能增加未声明行为。此阶段不改任何算法或生产默认。失败止损：先修基线的可复现/测量问题，不能把不稳定 baseline 当优化目标。

### 16.2 P1 — SAW-INT4 与唯一 KV runtime

工作：创建 API/view/format/allocator contracts；迁移现有 seam responsibility 到一个新 owner（保留 legacy path），冲突 guard；写 CPU+HIP codec、dense attention 与 batch/recorded path、save/load/row bytes isolation；测试 K-only、scale variants，再挑 candidate。短流与长 dense prefill 不应比现行差太多，检查质量优先。新增 feature declarations/selector tests 与独立 build。若 native row bridge 可证明兼容，支持现有 prefix save/load（独立 namespace）。如果 SAW 520 B 却比 Turbo 464 B 大，记录该代价，不削弱 V 到3 bit 来回避用户选择。

交付：`SAW-DESIGN.md`、`LAYOUT.md`、`VERIFICATION.md`、module integration、tests/bench manifest。验收：CPU exact format、HIP same-repr output、batch/rollback/graph/row-archive、全模型短中长质量；至少 64K 和 262K capacity 探索（允许 512K 需 offload）。若性能无益，保留为可选质量/组合基础，不改默认。

### 16.3 P2 — BFLA V2 稀疏 prefill

工作：查明 pinned BFLA V2 reference 的 indexer 参数、Ratio-K、protected tail；实际 `attn`/`attn_rows`/`attn_run` 的 prefill n 形态 probe；写 independent reference plan 和 all-support kernel，接 native Q8，再接 SAW；实现 incremental index、list selector、protected tail、chunked prefix；硬件剖析 break-even。每个 phase 保证未选 token 仍可访问。对 `max-context` 变化与 `chunk_` 真实 n 做评测，不重复历史大 `score_` 预算错误。

交付：BFLA-provider + independent tests + measured sparse/dense thresholds；按长度/真实支持比例切换的明确 profile。验收：all-support 同表示正确、future keys 完全遮挡、sparse mask temporary、短档无回归/长档收益、SAW 组合质量。失败止损：若 sparse scalar 比 dense GEMM 慢，先保留算法 reference/选择器，不宣称生产 SOTA；考虑 tile sharing/blocked dequant/更高层入口，不能把稀疏率伪装速度。

### 16.4 P3 — HachiWare 生命周期

工作：calibration pipeline 与 routing hash；pre-RoPE capture；small SVD oracle、out-of-core factorization；EB、anchor、active bank、causal lagged refresh；tail policy、sealing transaction、allocation/accounting、checkpoint/replay；native lookup rollback 与 BGEN。先 8K/32K，后 64K/128K/256K；确认 seal peak 和 host memory。生产 default 要求至少一个质量可靠且净收益的 profile。不能用论文 16× 作为 rank 约束，也不能在 only 20 KV heads 上写 32 SCB。

交付：`routing.json`（真实产生）、calibration manifest、factor/active/archive specs、quality/Pareto sweep 与 capacity ledger。验收：norm/rope 一致、randomized vs exact 小矩阵、shared factor error、active ids/EB holes、multi-turn recall、refresh spikes、cache restore/replay、旧资源真实释放；组合 BFLA/SAW 后再测。若 one-shot 512K 不能在资源内完成，停在经过验收的较短长度，单独开展 segmented/host path。

### 16.5 P4 — LeapQuant

工作：native GDN math capture → pure window oracle → quant residual+comp/smoothing → HIP readout+commit → shadow/mirror correctness → exact rollback/snapshot → bandwidth path → capacity path（如果 ABI 完整）。卷积保持 FP32，状态 8 bit 初始；不动 attention provider。`save_layer`、`read marks`、`window/keep`、`step/keep_step`、`bind/copy_seq` 全需 callmap。记录 mirror/staging/snapshots 真实占用。保留原生 GDN 对照。

交付：`LEAP-STATE.md`、`ROLLBACK.md`、GDN state trajectory tests、performance+memory report。验收：长轨迹和完整 logits、W/comp sensitivity、graphs/batch/rollback、no extra quantization on checkpoint；只有移除 full state mirror 后才宣布容量压缩。若只实现数学 reference 而无净收益，留实验 feature；不为了 45 MiB 名义节省破坏整个 engine state ABI。

### 16.6 P5 — 组合与生产迁移

工作：冻结实际通过的四算法 profile；全组合与 ablation；验证 stable-checkpoint/resident-trim、native suffix lookup、HTTP、prefix/restore/rollbacks、资源准入。所有 experiment env 与旧 Turbo mode 隔离。对 262K 满载、长生成、并发、冷/热、512-output 做真实验收。完成 archive namespace 与回退方案，切换 launcher 只在具名签收后。删除已废弃的重复 KV hook 代码和旧默认引用（保留已固定的历史构建/文档、旧 cache 可回放窗口），清理无用接口不携带 dead assumption。未通过的 candidate 不强行进入生产。

### 16.7 P6 — YaRN 512K 与长时优化（独立扩展）

工作：固定 factor2/positions/rope identity；同样 YaRN baseline；512K first prefill peak、Hachi seal/offload、EB multi-turn、Leap 64K generation、双流 admission；如必要，研发 segmented Hachi 独立算法并命名；图复用、factor quantization、INT8 dot、host IO 与 expert planner 优化只在有明确 profiler 证据时引入。验收 524280+8、523776+512 的完整请求、10240/10240 slots（如果实际可能）、真实 P95/quality。不能把设置 max_context=524288 当成功。超 512K/多卡/其他模型另议。

### 16.8 任务依赖与评审粒度

P0 是全部前置；P1/P2/P3 共享 KV runtime interface，P2 不依赖 Hachi；P4 数学/codec 可与 P1 并行，但接入 lifecycle 需统一 state owner；P5 依赖各自已验收的实现与独立开关；P6 依赖 P5。每个 PR/commit 仅改变一个完整责任，带自己的 failed-before/pass-after、numeric/perf gate 与 rollback。避免一个 PR 一次重写四种算法；也不要为“少改文件”将全局状态藏在一个 seam。一次 cutover 完成后删除重复实现路径，保留可验证基线，不留下两个 owner 或无条件 fallback。

---

## 17. 风险登记与明确拒绝的替代方案

| 风险 | 暴露信号 | 处理 |
|---|---|---|
| SAW 520 B 大于现有 Turbo 464 B | 256K 多 140 MiB；expert/cache headroom 降低 | 质量/性能证明净收益；通过 Hachi 回收结构冗余，不虚报压缩 |
| Hachi prefill/SVD peak OOM | post-seal fit 但 capture/old dense/new bank 并存 | 分相位预算、host/out-of-core、preflight、短档先行 |
| BFLA scalar sparse 慢于 dense GEMM | pair 降低但 TTFT 变慢 | 实测 c_sparse/c_dense，tile-local break-even，短档 dense |
| GQA mapping 错误 | 8 Q heads 混用 K、logits 漂移 | 几何 manifest、physical head 分组测试 |
| pre/post-RoPE/YaRN 混淆 | K reconstruction cosine 好但 attention 差 | explicit domain、absolute ids、same rope identity |
| anchor late layer 因果依赖 | 早层需未产生 Q | lagged immutable bank，标为变体、对照质量 |
| EB 永久删未来关键 token | multi-turn QA 下降 | calibrated routing、保守 κ、replay/明确限制 |
| speculative rejected suffix 污染 | 第 N 步后不可复现/窗口相位错 | pending transaction/accepted prefix oracle |
| GDN mirror 仍全读写 | nominal INT8 capacity/速度未改善 | 逐级交付 L0/L1/L2/L3；只报告实测 |
| snapshot width collision | 同宽不同 layout/YaRN 被误恢复 | versioned identity 与 namespace，不信 row bytes alone |
| native inline ABI 不可 seam | 缺 hit/错误 lifecycle | 产品 driver 或停在明确 subset，不改 upstream |
| GPU graph stale pointer | 重 bind/refresh 后 sporadic crash | generation/graph key、event fences、invalidate |
| batch fast-path 回归 | stdout 中断、190/512 tokens 等历史症状 | 4096/4097 双流测试、守住 gate until proven |
| host memory/allocator stalls | TTFT 1–2s spike、RSS/cgroup 压力 | 保留 stable-checkpoint/resident-trim guard、bounded spill |
| model degenerate loop 导致高吞吐 | unique 降/period≈1/copy hit 虚高 | 真实 prompts、quality loop gate、draft metrics |
| 配置/README 漂移 | 实际 524K 却引用 262K | manifest 从实际代码/JSON 生成，历史标 date/hash |
| paper code/version 不匹配 | reference 细节未经复核 | 固定来源与 commit、差异台账；不宣称完整复现 |

拒绝的默认方案：把四个论文仓库作为四份运行时依赖并行接入（硬件不符、重复 owner）；先把 512K 写成必须全权重/全状态常驻（首次 prefill 峰值未证明）；以 2-bit 再降质量换容量（已明确用户不需要）；先优化 DFlash2（历史负收益、模型无 MTP）；修改上游来方便新数据结构（违反 repo hard constraint）；把所有缓存做全局单一 INT4 量化（低秩 factors 与 recurrent states 不同）；仅以短 512 速度作为 SOTA（任务质量/长上下文目标不相容）；用一次均值代替真实双流/长生成/回滚验收。采用唯一 owner + 最小独立 providers、阶段性验证与显式拒绝。

## 18. 交付 Definition of Done 与本设计未决项

**不是「四模块编译完成」而是以下证据齐全：**上游工作树干净、唯一 seam owner/依赖闭合/feature off bit-parity；四种算法各自的 CPU/HIP/真实 engine 测试、完整组合质量；真实长上下文与长生成，native suffix lookup、真实 BGEN、graph、session replay/restore 行为可解释；资源 ledger 显示实际 peak 与净收益（含 seal/host IO/mirror/snapshot），当前 262K profile 成功；512K profile 若宣称支持必须单独通过；无 silent fallback、无 repeated-loop 假性能、错误可具名定位；部署与回退的配置/二进制/缓存 namespace 一致；所有未通过的测试与未测项记录清楚。

以下是本设计阶段尚未确定或需要实证的关键事项：

1. 当前实际本机仓库是否恰为 `f9a45be7...`，GGUF sha256、ROCm/driver、RAM/cgroup、PCIe、device occupancy 与现行 service 实际默认。读取公开/连接仓库并不等于登录该 GPU。
2. BFLA V2 精确 Lightning-style indexer formula、official code commit、ratio defaults；SAW 官方量化 convention；LeapQuant smoothing/comp fitting 实现。设计已根据论文主要机制给出适配，不冒充逐行复现；实现前固定作者代码、许可及差异。
3. HachiWare semantic calibration 的真实 Sage scores、rank/κ/anchor 最佳点、lagged refresh 质量、one-shot 512K 资源可行性。无假造 routing。
4. 关键 upstream 动态 callmap、inline lifecycle 的可接入性，特别是 Hachi variable-length archive、LeapQuant 真正释放 FP32 mirror、graph capture 在新 bank 的适配。若只能实现受控 replay/带宽路径，明确功能等级并限制上线。
5. 哪个新 profile 在本机真正比 native/current Turbo 净收益。本文不提供未经运行的 tok/s、显存峰值、准确率承诺。最终默认位宽与 rank 由实测 acceptance 决定。

本方案选择 Markdown、独立的 `kv-runtime` owner、SAW 520 B 的参考布局、Hachi lagged refresh、Leap 先 mirror 后完整状态 owner、先 262K 再 512K，均是设计决策而非用户另行授权的代码更改。没有改动任何仓库文件或部署。以下附录给出可复算的预算和测试登记册，便于实施者用实测替换参数，而不是靠主观估计写代码。

---

## 附录 A：稠密缓存容量与准入敏感度 [C]
以下不是实际显存日志。用完整 GGUF 文件字节作为参考驻留 W，16 GiB 作为理论容量；`seq` 是实际同时保有状态的序列数，表内各序列取同长度。固定每序列原生 GDN FP32 矩阵 60 MiB，另加按 k_heads=16 假设得到的卷积历史 2.8125 MiB；真实几何不同则替换。剩余=`16 GiB−W−seq*(KV+GDN)−overhead`；三种 overhead 512/768/1024 MiB 分别代表假设的所有其他显存，包括驱动/临时/图/reserve 等，不能再把同一 reserve 加一次。剩余负数表示在该假设下不能全驻留，不代表程序一定 OOM（可以权重弹性/host）。剩余正数也不是可运行证明。长档留出生成 token，表中的 T 是实际总历史，不是单纯 prompt 长度。
| 场景 | T/seq | seq | 布局 | B/层/token | KV bytes | KV MiB | GDN MiB | 相对 Turbo4K3V 增减 MiB | 余量512 | 余量768 | 余量1024 | 768筛选 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A-001 | 8192 | 1 | FP16 | 2048 | 167772160 | 160.00 | 62.81 | 123.75 | 1495.48 | 1239.48 | 983.48 | 参考可容 |
| A-002 | 8192 | 1 | Q8_0 | 1088 | 89128960 | 85.00 | 62.81 | 48.75 | 1570.48 | 1314.48 | 1058.48 | 参考可容 |
| A-003 | 8192 | 1 | Turbo3V | 744 | 60948480 | 58.12 | 62.81 | 21.88 | 1597.36 | 1341.36 | 1085.36 | 参考可容 |
| A-004 | 8192 | 1 | Turbo4K3V | 464 | 38010880 | 36.25 | 62.81 | 0.00 | 1619.23 | 1363.23 | 1107.23 | 参考可容 |
| A-005 | 8192 | 1 | SAW520 | 520 | 42598400 | 40.62 | 62.81 | 4.38 | 1614.86 | 1358.86 | 1102.86 | 参考可容 |
| A-006 | 8192 | 1 | SAW528 | 528 | 43253760 | 41.25 | 62.81 | 5.00 | 1614.23 | 1358.23 | 1102.23 | 参考可容 |
| A-007 | 8192 | 1 | SAW544 | 544 | 44564480 | 42.50 | 62.81 | 6.25 | 1612.98 | 1356.98 | 1100.98 | 参考可容 |
| A-008 | 8192 | 1 | SAW576 | 576 | 47185920 | 45.00 | 62.81 | 8.75 | 1610.48 | 1354.48 | 1098.48 | 参考可容 |
| A-009 | 8192 | 2 | FP16 | 2048 | 335544320 | 320.00 | 125.62 | 247.50 | 1272.67 | 1016.67 | 760.67 | 参考可容 |
| A-010 | 8192 | 2 | Q8_0 | 1088 | 178257920 | 170.00 | 125.62 | 97.50 | 1422.67 | 1166.67 | 910.67 | 参考可容 |
| A-011 | 8192 | 2 | Turbo3V | 744 | 121896960 | 116.25 | 125.62 | 43.75 | 1476.42 | 1220.42 | 964.42 | 参考可容 |
| A-012 | 8192 | 2 | Turbo4K3V | 464 | 76021760 | 72.50 | 125.62 | 0.00 | 1520.17 | 1264.17 | 1008.17 | 参考可容 |
| A-013 | 8192 | 2 | SAW520 | 520 | 85196800 | 81.25 | 125.62 | 8.75 | 1511.42 | 1255.42 | 999.42 | 参考可容 |
| A-014 | 8192 | 2 | SAW528 | 528 | 86507520 | 82.50 | 125.62 | 10.00 | 1510.17 | 1254.17 | 998.17 | 参考可容 |
| A-015 | 8192 | 2 | SAW544 | 544 | 89128960 | 85.00 | 125.62 | 12.50 | 1507.67 | 1251.67 | 995.67 | 参考可容 |
| A-016 | 8192 | 2 | SAW576 | 576 | 94371840 | 90.00 | 125.62 | 17.50 | 1502.67 | 1246.67 | 990.67 | 参考可容 |
| A-017 | 8192 | 3 | FP16 | 2048 | 503316480 | 480.00 | 188.44 | 371.25 | 1049.86 | 793.86 | 537.86 | 参考可容 |
| A-018 | 8192 | 3 | Q8_0 | 1088 | 267386880 | 255.00 | 188.44 | 146.25 | 1274.86 | 1018.86 | 762.86 | 参考可容 |
| A-019 | 8192 | 3 | Turbo3V | 744 | 182845440 | 174.38 | 188.44 | 65.62 | 1355.48 | 1099.48 | 843.48 | 参考可容 |
| A-020 | 8192 | 3 | Turbo4K3V | 464 | 114032640 | 108.75 | 188.44 | 0.00 | 1421.11 | 1165.11 | 909.11 | 参考可容 |
| A-021 | 8192 | 3 | SAW520 | 520 | 127795200 | 121.88 | 188.44 | 13.12 | 1407.98 | 1151.98 | 895.98 | 参考可容 |
| A-022 | 8192 | 3 | SAW528 | 528 | 129761280 | 123.75 | 188.44 | 15.00 | 1406.11 | 1150.11 | 894.11 | 参考可容 |
| A-023 | 8192 | 3 | SAW544 | 544 | 133693440 | 127.50 | 188.44 | 18.75 | 1402.36 | 1146.36 | 890.36 | 参考可容 |
| A-024 | 8192 | 3 | SAW576 | 576 | 141557760 | 135.00 | 188.44 | 26.25 | 1394.86 | 1138.86 | 882.86 | 参考可容 |
| A-025 | 16384 | 1 | FP16 | 2048 | 335544320 | 320.00 | 62.81 | 247.50 | 1335.48 | 1079.48 | 823.48 | 参考可容 |
| A-026 | 16384 | 1 | Q8_0 | 1088 | 178257920 | 170.00 | 62.81 | 97.50 | 1485.48 | 1229.48 | 973.48 | 参考可容 |
| A-027 | 16384 | 1 | Turbo3V | 744 | 121896960 | 116.25 | 62.81 | 43.75 | 1539.23 | 1283.23 | 1027.23 | 参考可容 |
| A-028 | 16384 | 1 | Turbo4K3V | 464 | 76021760 | 72.50 | 62.81 | 0.00 | 1582.98 | 1326.98 | 1070.98 | 参考可容 |
| A-029 | 16384 | 1 | SAW520 | 520 | 85196800 | 81.25 | 62.81 | 8.75 | 1574.23 | 1318.23 | 1062.23 | 参考可容 |
| A-030 | 16384 | 1 | SAW528 | 528 | 86507520 | 82.50 | 62.81 | 10.00 | 1572.98 | 1316.98 | 1060.98 | 参考可容 |
| A-031 | 16384 | 1 | SAW544 | 544 | 89128960 | 85.00 | 62.81 | 12.50 | 1570.48 | 1314.48 | 1058.48 | 参考可容 |
| A-032 | 16384 | 1 | SAW576 | 576 | 94371840 | 90.00 | 62.81 | 17.50 | 1565.48 | 1309.48 | 1053.48 | 参考可容 |
| A-033 | 16384 | 2 | FP16 | 2048 | 671088640 | 640.00 | 125.62 | 495.00 | 952.67 | 696.67 | 440.67 | 参考可容 |
| A-034 | 16384 | 2 | Q8_0 | 1088 | 356515840 | 340.00 | 125.62 | 195.00 | 1252.67 | 996.67 | 740.67 | 参考可容 |
| A-035 | 16384 | 2 | Turbo3V | 744 | 243793920 | 232.50 | 125.62 | 87.50 | 1360.17 | 1104.17 | 848.17 | 参考可容 |
| A-036 | 16384 | 2 | Turbo4K3V | 464 | 152043520 | 145.00 | 125.62 | 0.00 | 1447.67 | 1191.67 | 935.67 | 参考可容 |
| A-037 | 16384 | 2 | SAW520 | 520 | 170393600 | 162.50 | 125.62 | 17.50 | 1430.17 | 1174.17 | 918.17 | 参考可容 |
| A-038 | 16384 | 2 | SAW528 | 528 | 173015040 | 165.00 | 125.62 | 20.00 | 1427.67 | 1171.67 | 915.67 | 参考可容 |
| A-039 | 16384 | 2 | SAW544 | 544 | 178257920 | 170.00 | 125.62 | 25.00 | 1422.67 | 1166.67 | 910.67 | 参考可容 |
| A-040 | 16384 | 2 | SAW576 | 576 | 188743680 | 180.00 | 125.62 | 35.00 | 1412.67 | 1156.67 | 900.67 | 参考可容 |
| A-041 | 16384 | 3 | FP16 | 2048 | 1006632960 | 960.00 | 188.44 | 742.50 | 569.86 | 313.86 | 57.86 | 参考可容 |
| A-042 | 16384 | 3 | Q8_0 | 1088 | 534773760 | 510.00 | 188.44 | 292.50 | 1019.86 | 763.86 | 507.86 | 参考可容 |
| A-043 | 16384 | 3 | Turbo3V | 744 | 365690880 | 348.75 | 188.44 | 131.25 | 1181.11 | 925.11 | 669.11 | 参考可容 |
| A-044 | 16384 | 3 | Turbo4K3V | 464 | 228065280 | 217.50 | 188.44 | 0.00 | 1312.36 | 1056.36 | 800.36 | 参考可容 |
| A-045 | 16384 | 3 | SAW520 | 520 | 255590400 | 243.75 | 188.44 | 26.25 | 1286.11 | 1030.11 | 774.11 | 参考可容 |
| A-046 | 16384 | 3 | SAW528 | 528 | 259522560 | 247.50 | 188.44 | 30.00 | 1282.36 | 1026.36 | 770.36 | 参考可容 |
| A-047 | 16384 | 3 | SAW544 | 544 | 267386880 | 255.00 | 188.44 | 37.50 | 1274.86 | 1018.86 | 762.86 | 参考可容 |
| A-048 | 16384 | 3 | SAW576 | 576 | 283115520 | 270.00 | 188.44 | 52.50 | 1259.86 | 1003.86 | 747.86 | 参考可容 |
| A-049 | 32768 | 1 | FP16 | 2048 | 671088640 | 640.00 | 62.81 | 495.00 | 1015.48 | 759.48 | 503.48 | 参考可容 |
| A-050 | 32768 | 1 | Q8_0 | 1088 | 356515840 | 340.00 | 62.81 | 195.00 | 1315.48 | 1059.48 | 803.48 | 参考可容 |
| A-051 | 32768 | 1 | Turbo3V | 744 | 243793920 | 232.50 | 62.81 | 87.50 | 1422.98 | 1166.98 | 910.98 | 参考可容 |
| A-052 | 32768 | 1 | Turbo4K3V | 464 | 152043520 | 145.00 | 62.81 | 0.00 | 1510.48 | 1254.48 | 998.48 | 参考可容 |
| A-053 | 32768 | 1 | SAW520 | 520 | 170393600 | 162.50 | 62.81 | 17.50 | 1492.98 | 1236.98 | 980.98 | 参考可容 |
| A-054 | 32768 | 1 | SAW528 | 528 | 173015040 | 165.00 | 62.81 | 20.00 | 1490.48 | 1234.48 | 978.48 | 参考可容 |
| A-055 | 32768 | 1 | SAW544 | 544 | 178257920 | 170.00 | 62.81 | 25.00 | 1485.48 | 1229.48 | 973.48 | 参考可容 |
| A-056 | 32768 | 1 | SAW576 | 576 | 188743680 | 180.00 | 62.81 | 35.00 | 1475.48 | 1219.48 | 963.48 | 参考可容 |
| A-057 | 32768 | 2 | FP16 | 2048 | 1342177280 | 1280.00 | 125.62 | 990.00 | 312.67 | 56.67 | -199.33 | 参考可容 |
| A-058 | 32768 | 2 | Q8_0 | 1088 | 713031680 | 680.00 | 125.62 | 390.00 | 912.67 | 656.67 | 400.67 | 参考可容 |
| A-059 | 32768 | 2 | Turbo3V | 744 | 487587840 | 465.00 | 125.62 | 175.00 | 1127.67 | 871.67 | 615.67 | 参考可容 |
| A-060 | 32768 | 2 | Turbo4K3V | 464 | 304087040 | 290.00 | 125.62 | 0.00 | 1302.67 | 1046.67 | 790.67 | 参考可容 |
| A-061 | 32768 | 2 | SAW520 | 520 | 340787200 | 325.00 | 125.62 | 35.00 | 1267.67 | 1011.67 | 755.67 | 参考可容 |
| A-062 | 32768 | 2 | SAW528 | 528 | 346030080 | 330.00 | 125.62 | 40.00 | 1262.67 | 1006.67 | 750.67 | 参考可容 |
| A-063 | 32768 | 2 | SAW544 | 544 | 356515840 | 340.00 | 125.62 | 50.00 | 1252.67 | 996.67 | 740.67 | 参考可容 |
| A-064 | 32768 | 2 | SAW576 | 576 | 377487360 | 360.00 | 125.62 | 70.00 | 1232.67 | 976.67 | 720.67 | 参考可容 |
| A-065 | 32768 | 3 | FP16 | 2048 | 2013265920 | 1920.00 | 188.44 | 1485.00 | -390.14 | -646.14 | -902.14 | 参考超额 |
| A-066 | 32768 | 3 | Q8_0 | 1088 | 1069547520 | 1020.00 | 188.44 | 585.00 | 509.86 | 253.86 | -2.14 | 参考可容 |
| A-067 | 32768 | 3 | Turbo3V | 744 | 731381760 | 697.50 | 188.44 | 262.50 | 832.36 | 576.36 | 320.36 | 参考可容 |
| A-068 | 32768 | 3 | Turbo4K3V | 464 | 456130560 | 435.00 | 188.44 | 0.00 | 1094.86 | 838.86 | 582.86 | 参考可容 |
| A-069 | 32768 | 3 | SAW520 | 520 | 511180800 | 487.50 | 188.44 | 52.50 | 1042.36 | 786.36 | 530.36 | 参考可容 |
| A-070 | 32768 | 3 | SAW528 | 528 | 519045120 | 495.00 | 188.44 | 60.00 | 1034.86 | 778.86 | 522.86 | 参考可容 |
| A-071 | 32768 | 3 | SAW544 | 544 | 534773760 | 510.00 | 188.44 | 75.00 | 1019.86 | 763.86 | 507.86 | 参考可容 |
| A-072 | 32768 | 3 | SAW576 | 576 | 566231040 | 540.00 | 188.44 | 105.00 | 989.86 | 733.86 | 477.86 | 参考可容 |
| A-073 | 65536 | 1 | FP16 | 2048 | 1342177280 | 1280.00 | 62.81 | 990.00 | 375.48 | 119.48 | -136.52 | 参考可容 |
| A-074 | 65536 | 1 | Q8_0 | 1088 | 713031680 | 680.00 | 62.81 | 390.00 | 975.48 | 719.48 | 463.48 | 参考可容 |
| A-075 | 65536 | 1 | Turbo3V | 744 | 487587840 | 465.00 | 62.81 | 175.00 | 1190.48 | 934.48 | 678.48 | 参考可容 |
| A-076 | 65536 | 1 | Turbo4K3V | 464 | 304087040 | 290.00 | 62.81 | 0.00 | 1365.48 | 1109.48 | 853.48 | 参考可容 |
| A-077 | 65536 | 1 | SAW520 | 520 | 340787200 | 325.00 | 62.81 | 35.00 | 1330.48 | 1074.48 | 818.48 | 参考可容 |
| A-078 | 65536 | 1 | SAW528 | 528 | 346030080 | 330.00 | 62.81 | 40.00 | 1325.48 | 1069.48 | 813.48 | 参考可容 |
| A-079 | 65536 | 1 | SAW544 | 544 | 356515840 | 340.00 | 62.81 | 50.00 | 1315.48 | 1059.48 | 803.48 | 参考可容 |
| A-080 | 65536 | 1 | SAW576 | 576 | 377487360 | 360.00 | 62.81 | 70.00 | 1295.48 | 1039.48 | 783.48 | 参考可容 |
| A-081 | 65536 | 2 | FP16 | 2048 | 2684354560 | 2560.00 | 125.62 | 1980.00 | -967.33 | -1223.33 | -1479.33 | 参考超额 |
| A-082 | 65536 | 2 | Q8_0 | 1088 | 1426063360 | 1360.00 | 125.62 | 780.00 | 232.67 | -23.33 | -279.33 | 参考超额 |
| A-083 | 65536 | 2 | Turbo3V | 744 | 975175680 | 930.00 | 125.62 | 350.00 | 662.67 | 406.67 | 150.67 | 参考可容 |
| A-084 | 65536 | 2 | Turbo4K3V | 464 | 608174080 | 580.00 | 125.62 | 0.00 | 1012.67 | 756.67 | 500.67 | 参考可容 |
| A-085 | 65536 | 2 | SAW520 | 520 | 681574400 | 650.00 | 125.62 | 70.00 | 942.67 | 686.67 | 430.67 | 参考可容 |
| A-086 | 65536 | 2 | SAW528 | 528 | 692060160 | 660.00 | 125.62 | 80.00 | 932.67 | 676.67 | 420.67 | 参考可容 |
| A-087 | 65536 | 2 | SAW544 | 544 | 713031680 | 680.00 | 125.62 | 100.00 | 912.67 | 656.67 | 400.67 | 参考可容 |
| A-088 | 65536 | 2 | SAW576 | 576 | 754974720 | 720.00 | 125.62 | 140.00 | 872.67 | 616.67 | 360.67 | 参考可容 |
| A-089 | 65536 | 3 | FP16 | 2048 | 4026531840 | 3840.00 | 188.44 | 2970.00 | -2310.14 | -2566.14 | -2822.14 | 参考超额 |
| A-090 | 65536 | 3 | Q8_0 | 1088 | 2139095040 | 2040.00 | 188.44 | 1170.00 | -510.14 | -766.14 | -1022.14 | 参考超额 |
| A-091 | 65536 | 3 | Turbo3V | 744 | 1462763520 | 1395.00 | 188.44 | 525.00 | 134.86 | -121.14 | -377.14 | 参考超额 |
| A-092 | 65536 | 3 | Turbo4K3V | 464 | 912261120 | 870.00 | 188.44 | 0.00 | 659.86 | 403.86 | 147.86 | 参考可容 |
| A-093 | 65536 | 3 | SAW520 | 520 | 1022361600 | 975.00 | 188.44 | 105.00 | 554.86 | 298.86 | 42.86 | 参考可容 |
| A-094 | 65536 | 3 | SAW528 | 528 | 1038090240 | 990.00 | 188.44 | 120.00 | 539.86 | 283.86 | 27.86 | 参考可容 |
| A-095 | 65536 | 3 | SAW544 | 544 | 1069547520 | 1020.00 | 188.44 | 150.00 | 509.86 | 253.86 | -2.14 | 参考可容 |
| A-096 | 65536 | 3 | SAW576 | 576 | 1132462080 | 1080.00 | 188.44 | 210.00 | 449.86 | 193.86 | -62.14 | 参考可容 |
| A-097 | 98304 | 1 | FP16 | 2048 | 2013265920 | 1920.00 | 62.81 | 1485.00 | -264.52 | -520.52 | -776.52 | 参考超额 |
| A-098 | 98304 | 1 | Q8_0 | 1088 | 1069547520 | 1020.00 | 62.81 | 585.00 | 635.48 | 379.48 | 123.48 | 参考可容 |
| A-099 | 98304 | 1 | Turbo3V | 744 | 731381760 | 697.50 | 62.81 | 262.50 | 957.98 | 701.98 | 445.98 | 参考可容 |
| A-100 | 98304 | 1 | Turbo4K3V | 464 | 456130560 | 435.00 | 62.81 | 0.00 | 1220.48 | 964.48 | 708.48 | 参考可容 |
| A-101 | 98304 | 1 | SAW520 | 520 | 511180800 | 487.50 | 62.81 | 52.50 | 1167.98 | 911.98 | 655.98 | 参考可容 |
| A-102 | 98304 | 1 | SAW528 | 528 | 519045120 | 495.00 | 62.81 | 60.00 | 1160.48 | 904.48 | 648.48 | 参考可容 |
| A-103 | 98304 | 1 | SAW544 | 544 | 534773760 | 510.00 | 62.81 | 75.00 | 1145.48 | 889.48 | 633.48 | 参考可容 |
| A-104 | 98304 | 1 | SAW576 | 576 | 566231040 | 540.00 | 62.81 | 105.00 | 1115.48 | 859.48 | 603.48 | 参考可容 |
| A-105 | 98304 | 2 | FP16 | 2048 | 4026531840 | 3840.00 | 125.62 | 2970.00 | -2247.33 | -2503.33 | -2759.33 | 参考超额 |
| A-106 | 98304 | 2 | Q8_0 | 1088 | 2139095040 | 2040.00 | 125.62 | 1170.00 | -447.33 | -703.33 | -959.33 | 参考超额 |
| A-107 | 98304 | 2 | Turbo3V | 744 | 1462763520 | 1395.00 | 125.62 | 525.00 | 197.67 | -58.33 | -314.33 | 参考超额 |
| A-108 | 98304 | 2 | Turbo4K3V | 464 | 912261120 | 870.00 | 125.62 | 0.00 | 722.67 | 466.67 | 210.67 | 参考可容 |
| A-109 | 98304 | 2 | SAW520 | 520 | 1022361600 | 975.00 | 125.62 | 105.00 | 617.67 | 361.67 | 105.67 | 参考可容 |
| A-110 | 98304 | 2 | SAW528 | 528 | 1038090240 | 990.00 | 125.62 | 120.00 | 602.67 | 346.67 | 90.67 | 参考可容 |
| A-111 | 98304 | 2 | SAW544 | 544 | 1069547520 | 1020.00 | 125.62 | 150.00 | 572.67 | 316.67 | 60.67 | 参考可容 |
| A-112 | 98304 | 2 | SAW576 | 576 | 1132462080 | 1080.00 | 125.62 | 210.00 | 512.67 | 256.67 | 0.67 | 参考可容 |
| A-113 | 98304 | 3 | FP16 | 2048 | 6039797760 | 5760.00 | 188.44 | 4455.00 | -4230.14 | -4486.14 | -4742.14 | 参考超额 |
| A-114 | 98304 | 3 | Q8_0 | 1088 | 3208642560 | 3060.00 | 188.44 | 1755.00 | -1530.14 | -1786.14 | -2042.14 | 参考超额 |
| A-115 | 98304 | 3 | Turbo3V | 744 | 2194145280 | 2092.50 | 188.44 | 787.50 | -562.64 | -818.64 | -1074.64 | 参考超额 |
| A-116 | 98304 | 3 | Turbo4K3V | 464 | 1368391680 | 1305.00 | 188.44 | 0.00 | 224.86 | -31.14 | -287.14 | 参考超额 |
| A-117 | 98304 | 3 | SAW520 | 520 | 1533542400 | 1462.50 | 188.44 | 157.50 | 67.36 | -188.64 | -444.64 | 参考超额 |
| A-118 | 98304 | 3 | SAW528 | 528 | 1557135360 | 1485.00 | 188.44 | 180.00 | 44.86 | -211.14 | -467.14 | 参考超额 |
| A-119 | 98304 | 3 | SAW544 | 544 | 1604321280 | 1530.00 | 188.44 | 225.00 | -0.14 | -256.14 | -512.14 | 参考超额 |
| A-120 | 98304 | 3 | SAW576 | 576 | 1698693120 | 1620.00 | 188.44 | 315.00 | -90.14 | -346.14 | -602.14 | 参考超额 |
| A-121 | 131072 | 1 | FP16 | 2048 | 2684354560 | 2560.00 | 62.81 | 1980.00 | -904.52 | -1160.52 | -1416.52 | 参考超额 |
| A-122 | 131072 | 1 | Q8_0 | 1088 | 1426063360 | 1360.00 | 62.81 | 780.00 | 295.48 | 39.48 | -216.52 | 参考可容 |
| A-123 | 131072 | 1 | Turbo3V | 744 | 975175680 | 930.00 | 62.81 | 350.00 | 725.48 | 469.48 | 213.48 | 参考可容 |
| A-124 | 131072 | 1 | Turbo4K3V | 464 | 608174080 | 580.00 | 62.81 | 0.00 | 1075.48 | 819.48 | 563.48 | 参考可容 |
| A-125 | 131072 | 1 | SAW520 | 520 | 681574400 | 650.00 | 62.81 | 70.00 | 1005.48 | 749.48 | 493.48 | 参考可容 |
| A-126 | 131072 | 1 | SAW528 | 528 | 692060160 | 660.00 | 62.81 | 80.00 | 995.48 | 739.48 | 483.48 | 参考可容 |
| A-127 | 131072 | 1 | SAW544 | 544 | 713031680 | 680.00 | 62.81 | 100.00 | 975.48 | 719.48 | 463.48 | 参考可容 |
| A-128 | 131072 | 1 | SAW576 | 576 | 754974720 | 720.00 | 62.81 | 140.00 | 935.48 | 679.48 | 423.48 | 参考可容 |
| A-129 | 131072 | 2 | FP16 | 2048 | 5368709120 | 5120.00 | 125.62 | 3960.00 | -3527.33 | -3783.33 | -4039.33 | 参考超额 |
| A-130 | 131072 | 2 | Q8_0 | 1088 | 2852126720 | 2720.00 | 125.62 | 1560.00 | -1127.33 | -1383.33 | -1639.33 | 参考超额 |
| A-131 | 131072 | 2 | Turbo3V | 744 | 1950351360 | 1860.00 | 125.62 | 700.00 | -267.33 | -523.33 | -779.33 | 参考超额 |
| A-132 | 131072 | 2 | Turbo4K3V | 464 | 1216348160 | 1160.00 | 125.62 | 0.00 | 432.67 | 176.67 | -79.33 | 参考可容 |
| A-133 | 131072 | 2 | SAW520 | 520 | 1363148800 | 1300.00 | 125.62 | 140.00 | 292.67 | 36.67 | -219.33 | 参考可容 |
| A-134 | 131072 | 2 | SAW528 | 528 | 1384120320 | 1320.00 | 125.62 | 160.00 | 272.67 | 16.67 | -239.33 | 参考可容 |
| A-135 | 131072 | 2 | SAW544 | 544 | 1426063360 | 1360.00 | 125.62 | 200.00 | 232.67 | -23.33 | -279.33 | 参考超额 |
| A-136 | 131072 | 2 | SAW576 | 576 | 1509949440 | 1440.00 | 125.62 | 280.00 | 152.67 | -103.33 | -359.33 | 参考超额 |
| A-137 | 131072 | 3 | FP16 | 2048 | 8053063680 | 7680.00 | 188.44 | 5940.00 | -6150.14 | -6406.14 | -6662.14 | 参考超额 |
| A-138 | 131072 | 3 | Q8_0 | 1088 | 4278190080 | 4080.00 | 188.44 | 2340.00 | -2550.14 | -2806.14 | -3062.14 | 参考超额 |
| A-139 | 131072 | 3 | Turbo3V | 744 | 2925527040 | 2790.00 | 188.44 | 1050.00 | -1260.14 | -1516.14 | -1772.14 | 参考超额 |
| A-140 | 131072 | 3 | Turbo4K3V | 464 | 1824522240 | 1740.00 | 188.44 | 0.00 | -210.14 | -466.14 | -722.14 | 参考超额 |
| A-141 | 131072 | 3 | SAW520 | 520 | 2044723200 | 1950.00 | 188.44 | 210.00 | -420.14 | -676.14 | -932.14 | 参考超额 |
| A-142 | 131072 | 3 | SAW528 | 528 | 2076180480 | 1980.00 | 188.44 | 240.00 | -450.14 | -706.14 | -962.14 | 参考超额 |
| A-143 | 131072 | 3 | SAW544 | 544 | 2139095040 | 2040.00 | 188.44 | 300.00 | -510.14 | -766.14 | -1022.14 | 参考超额 |
| A-144 | 131072 | 3 | SAW576 | 576 | 2264924160 | 2160.00 | 188.44 | 420.00 | -630.14 | -886.14 | -1142.14 | 参考超额 |
| A-145 | 196608 | 1 | FP16 | 2048 | 4026531840 | 3840.00 | 62.81 | 2970.00 | -2184.52 | -2440.52 | -2696.52 | 参考超额 |
| A-146 | 196608 | 1 | Q8_0 | 1088 | 2139095040 | 2040.00 | 62.81 | 1170.00 | -384.52 | -640.52 | -896.52 | 参考超额 |
| A-147 | 196608 | 1 | Turbo3V | 744 | 1462763520 | 1395.00 | 62.81 | 525.00 | 260.48 | 4.48 | -251.52 | 参考可容 |
| A-148 | 196608 | 1 | Turbo4K3V | 464 | 912261120 | 870.00 | 62.81 | 0.00 | 785.48 | 529.48 | 273.48 | 参考可容 |
| A-149 | 196608 | 1 | SAW520 | 520 | 1022361600 | 975.00 | 62.81 | 105.00 | 680.48 | 424.48 | 168.48 | 参考可容 |
| A-150 | 196608 | 1 | SAW528 | 528 | 1038090240 | 990.00 | 62.81 | 120.00 | 665.48 | 409.48 | 153.48 | 参考可容 |
| A-151 | 196608 | 1 | SAW544 | 544 | 1069547520 | 1020.00 | 62.81 | 150.00 | 635.48 | 379.48 | 123.48 | 参考可容 |
| A-152 | 196608 | 1 | SAW576 | 576 | 1132462080 | 1080.00 | 62.81 | 210.00 | 575.48 | 319.48 | 63.48 | 参考可容 |
| A-153 | 196608 | 2 | FP16 | 2048 | 8053063680 | 7680.00 | 125.62 | 5940.00 | -6087.33 | -6343.33 | -6599.33 | 参考超额 |
| A-154 | 196608 | 2 | Q8_0 | 1088 | 4278190080 | 4080.00 | 125.62 | 2340.00 | -2487.33 | -2743.33 | -2999.33 | 参考超额 |
| A-155 | 196608 | 2 | Turbo3V | 744 | 2925527040 | 2790.00 | 125.62 | 1050.00 | -1197.33 | -1453.33 | -1709.33 | 参考超额 |
| A-156 | 196608 | 2 | Turbo4K3V | 464 | 1824522240 | 1740.00 | 125.62 | 0.00 | -147.33 | -403.33 | -659.33 | 参考超额 |
| A-157 | 196608 | 2 | SAW520 | 520 | 2044723200 | 1950.00 | 125.62 | 210.00 | -357.33 | -613.33 | -869.33 | 参考超额 |
| A-158 | 196608 | 2 | SAW528 | 528 | 2076180480 | 1980.00 | 125.62 | 240.00 | -387.33 | -643.33 | -899.33 | 参考超额 |
| A-159 | 196608 | 2 | SAW544 | 544 | 2139095040 | 2040.00 | 125.62 | 300.00 | -447.33 | -703.33 | -959.33 | 参考超额 |
| A-160 | 196608 | 2 | SAW576 | 576 | 2264924160 | 2160.00 | 125.62 | 420.00 | -567.33 | -823.33 | -1079.33 | 参考超额 |
| A-161 | 196608 | 3 | FP16 | 2048 | 12079595520 | 11520.00 | 188.44 | 8910.00 | -9990.14 | -10246.14 | -10502.14 | 参考超额 |
| A-162 | 196608 | 3 | Q8_0 | 1088 | 6417285120 | 6120.00 | 188.44 | 3510.00 | -4590.14 | -4846.14 | -5102.14 | 参考超额 |
| A-163 | 196608 | 3 | Turbo3V | 744 | 4388290560 | 4185.00 | 188.44 | 1575.00 | -2655.14 | -2911.14 | -3167.14 | 参考超额 |
| A-164 | 196608 | 3 | Turbo4K3V | 464 | 2736783360 | 2610.00 | 188.44 | 0.00 | -1080.14 | -1336.14 | -1592.14 | 参考超额 |
| A-165 | 196608 | 3 | SAW520 | 520 | 3067084800 | 2925.00 | 188.44 | 315.00 | -1395.14 | -1651.14 | -1907.14 | 参考超额 |
| A-166 | 196608 | 3 | SAW528 | 528 | 3114270720 | 2970.00 | 188.44 | 360.00 | -1440.14 | -1696.14 | -1952.14 | 参考超额 |
| A-167 | 196608 | 3 | SAW544 | 544 | 3208642560 | 3060.00 | 188.44 | 450.00 | -1530.14 | -1786.14 | -2042.14 | 参考超额 |
| A-168 | 196608 | 3 | SAW576 | 576 | 3397386240 | 3240.00 | 188.44 | 630.00 | -1710.14 | -1966.14 | -2222.14 | 参考超额 |
| A-169 | 262144 | 1 | FP16 | 2048 | 5368709120 | 5120.00 | 62.81 | 3960.00 | -3464.52 | -3720.52 | -3976.52 | 参考超额 |
| A-170 | 262144 | 1 | Q8_0 | 1088 | 2852126720 | 2720.00 | 62.81 | 1560.00 | -1064.52 | -1320.52 | -1576.52 | 参考超额 |
| A-171 | 262144 | 1 | Turbo3V | 744 | 1950351360 | 1860.00 | 62.81 | 700.00 | -204.52 | -460.52 | -716.52 | 参考超额 |
| A-172 | 262144 | 1 | Turbo4K3V | 464 | 1216348160 | 1160.00 | 62.81 | 0.00 | 495.48 | 239.48 | -16.52 | 参考可容 |
| A-173 | 262144 | 1 | SAW520 | 520 | 1363148800 | 1300.00 | 62.81 | 140.00 | 355.48 | 99.48 | -156.52 | 参考可容 |
| A-174 | 262144 | 1 | SAW528 | 528 | 1384120320 | 1320.00 | 62.81 | 160.00 | 335.48 | 79.48 | -176.52 | 参考可容 |
| A-175 | 262144 | 1 | SAW544 | 544 | 1426063360 | 1360.00 | 62.81 | 200.00 | 295.48 | 39.48 | -216.52 | 参考可容 |
| A-176 | 262144 | 1 | SAW576 | 576 | 1509949440 | 1440.00 | 62.81 | 280.00 | 215.48 | -40.52 | -296.52 | 参考超额 |
| A-177 | 262144 | 2 | FP16 | 2048 | 10737418240 | 10240.00 | 125.62 | 7920.00 | -8647.33 | -8903.33 | -9159.33 | 参考超额 |
| A-178 | 262144 | 2 | Q8_0 | 1088 | 5704253440 | 5440.00 | 125.62 | 3120.00 | -3847.33 | -4103.33 | -4359.33 | 参考超额 |
| A-179 | 262144 | 2 | Turbo3V | 744 | 3900702720 | 3720.00 | 125.62 | 1400.00 | -2127.33 | -2383.33 | -2639.33 | 参考超额 |
| A-180 | 262144 | 2 | Turbo4K3V | 464 | 2432696320 | 2320.00 | 125.62 | 0.00 | -727.33 | -983.33 | -1239.33 | 参考超额 |
| A-181 | 262144 | 2 | SAW520 | 520 | 2726297600 | 2600.00 | 125.62 | 280.00 | -1007.33 | -1263.33 | -1519.33 | 参考超额 |
| A-182 | 262144 | 2 | SAW528 | 528 | 2768240640 | 2640.00 | 125.62 | 320.00 | -1047.33 | -1303.33 | -1559.33 | 参考超额 |
| A-183 | 262144 | 2 | SAW544 | 544 | 2852126720 | 2720.00 | 125.62 | 400.00 | -1127.33 | -1383.33 | -1639.33 | 参考超额 |
| A-184 | 262144 | 2 | SAW576 | 576 | 3019898880 | 2880.00 | 125.62 | 560.00 | -1287.33 | -1543.33 | -1799.33 | 参考超额 |
| A-185 | 262144 | 3 | FP16 | 2048 | 16106127360 | 15360.00 | 188.44 | 11880.00 | -13830.14 | -14086.14 | -14342.14 | 参考超额 |
| A-186 | 262144 | 3 | Q8_0 | 1088 | 8556380160 | 8160.00 | 188.44 | 4680.00 | -6630.14 | -6886.14 | -7142.14 | 参考超额 |
| A-187 | 262144 | 3 | Turbo3V | 744 | 5851054080 | 5580.00 | 188.44 | 2100.00 | -4050.14 | -4306.14 | -4562.14 | 参考超额 |
| A-188 | 262144 | 3 | Turbo4K3V | 464 | 3649044480 | 3480.00 | 188.44 | 0.00 | -1950.14 | -2206.14 | -2462.14 | 参考超额 |
| A-189 | 262144 | 3 | SAW520 | 520 | 4089446400 | 3900.00 | 188.44 | 420.00 | -2370.14 | -2626.14 | -2882.14 | 参考超额 |
| A-190 | 262144 | 3 | SAW528 | 528 | 4152360960 | 3960.00 | 188.44 | 480.00 | -2430.14 | -2686.14 | -2942.14 | 参考超额 |
| A-191 | 262144 | 3 | SAW544 | 544 | 4278190080 | 4080.00 | 188.44 | 600.00 | -2550.14 | -2806.14 | -3062.14 | 参考超额 |
| A-192 | 262144 | 3 | SAW576 | 576 | 4529848320 | 4320.00 | 188.44 | 840.00 | -2790.14 | -3046.14 | -3302.14 | 参考超额 |
| A-193 | 393216 | 1 | FP16 | 2048 | 8053063680 | 7680.00 | 62.81 | 5940.00 | -6024.52 | -6280.52 | -6536.52 | 参考超额 |
| A-194 | 393216 | 1 | Q8_0 | 1088 | 4278190080 | 4080.00 | 62.81 | 2340.00 | -2424.52 | -2680.52 | -2936.52 | 参考超额 |
| A-195 | 393216 | 1 | Turbo3V | 744 | 2925527040 | 2790.00 | 62.81 | 1050.00 | -1134.52 | -1390.52 | -1646.52 | 参考超额 |
| A-196 | 393216 | 1 | Turbo4K3V | 464 | 1824522240 | 1740.00 | 62.81 | 0.00 | -84.52 | -340.52 | -596.52 | 参考超额 |
| A-197 | 393216 | 1 | SAW520 | 520 | 2044723200 | 1950.00 | 62.81 | 210.00 | -294.52 | -550.52 | -806.52 | 参考超额 |
| A-198 | 393216 | 1 | SAW528 | 528 | 2076180480 | 1980.00 | 62.81 | 240.00 | -324.52 | -580.52 | -836.52 | 参考超额 |
| A-199 | 393216 | 1 | SAW544 | 544 | 2139095040 | 2040.00 | 62.81 | 300.00 | -384.52 | -640.52 | -896.52 | 参考超额 |
| A-200 | 393216 | 1 | SAW576 | 576 | 2264924160 | 2160.00 | 62.81 | 420.00 | -504.52 | -760.52 | -1016.52 | 参考超额 |
| A-201 | 393216 | 2 | FP16 | 2048 | 16106127360 | 15360.00 | 125.62 | 11880.00 | -13767.33 | -14023.33 | -14279.33 | 参考超额 |
| A-202 | 393216 | 2 | Q8_0 | 1088 | 8556380160 | 8160.00 | 125.62 | 4680.00 | -6567.33 | -6823.33 | -7079.33 | 参考超额 |
| A-203 | 393216 | 2 | Turbo3V | 744 | 5851054080 | 5580.00 | 125.62 | 2100.00 | -3987.33 | -4243.33 | -4499.33 | 参考超额 |
| A-204 | 393216 | 2 | Turbo4K3V | 464 | 3649044480 | 3480.00 | 125.62 | 0.00 | -1887.33 | -2143.33 | -2399.33 | 参考超额 |
| A-205 | 393216 | 2 | SAW520 | 520 | 4089446400 | 3900.00 | 125.62 | 420.00 | -2307.33 | -2563.33 | -2819.33 | 参考超额 |
| A-206 | 393216 | 2 | SAW528 | 528 | 4152360960 | 3960.00 | 125.62 | 480.00 | -2367.33 | -2623.33 | -2879.33 | 参考超额 |
| A-207 | 393216 | 2 | SAW544 | 544 | 4278190080 | 4080.00 | 125.62 | 600.00 | -2487.33 | -2743.33 | -2999.33 | 参考超额 |
| A-208 | 393216 | 2 | SAW576 | 576 | 4529848320 | 4320.00 | 125.62 | 840.00 | -2727.33 | -2983.33 | -3239.33 | 参考超额 |
| A-209 | 393216 | 3 | FP16 | 2048 | 24159191040 | 23040.00 | 188.44 | 17820.00 | -21510.14 | -21766.14 | -22022.14 | 参考超额 |
| A-210 | 393216 | 3 | Q8_0 | 1088 | 12834570240 | 12240.00 | 188.44 | 7020.00 | -10710.14 | -10966.14 | -11222.14 | 参考超额 |
| A-211 | 393216 | 3 | Turbo3V | 744 | 8776581120 | 8370.00 | 188.44 | 3150.00 | -6840.14 | -7096.14 | -7352.14 | 参考超额 |
| A-212 | 393216 | 3 | Turbo4K3V | 464 | 5473566720 | 5220.00 | 188.44 | 0.00 | -3690.14 | -3946.14 | -4202.14 | 参考超额 |
| A-213 | 393216 | 3 | SAW520 | 520 | 6134169600 | 5850.00 | 188.44 | 630.00 | -4320.14 | -4576.14 | -4832.14 | 参考超额 |
| A-214 | 393216 | 3 | SAW528 | 528 | 6228541440 | 5940.00 | 188.44 | 720.00 | -4410.14 | -4666.14 | -4922.14 | 参考超额 |
| A-215 | 393216 | 3 | SAW544 | 544 | 6417285120 | 6120.00 | 188.44 | 900.00 | -4590.14 | -4846.14 | -5102.14 | 参考超额 |
| A-216 | 393216 | 3 | SAW576 | 576 | 6794772480 | 6480.00 | 188.44 | 1260.00 | -4950.14 | -5206.14 | -5462.14 | 参考超额 |
| A-217 | 524288 | 1 | FP16 | 2048 | 10737418240 | 10240.00 | 62.81 | 7920.00 | -8584.52 | -8840.52 | -9096.52 | 参考超额 |
| A-218 | 524288 | 1 | Q8_0 | 1088 | 5704253440 | 5440.00 | 62.81 | 3120.00 | -3784.52 | -4040.52 | -4296.52 | 参考超额 |
| A-219 | 524288 | 1 | Turbo3V | 744 | 3900702720 | 3720.00 | 62.81 | 1400.00 | -2064.52 | -2320.52 | -2576.52 | 参考超额 |
| A-220 | 524288 | 1 | Turbo4K3V | 464 | 2432696320 | 2320.00 | 62.81 | 0.00 | -664.52 | -920.52 | -1176.52 | 参考超额 |
| A-221 | 524288 | 1 | SAW520 | 520 | 2726297600 | 2600.00 | 62.81 | 280.00 | -944.52 | -1200.52 | -1456.52 | 参考超额 |
| A-222 | 524288 | 1 | SAW528 | 528 | 2768240640 | 2640.00 | 62.81 | 320.00 | -984.52 | -1240.52 | -1496.52 | 参考超额 |
| A-223 | 524288 | 1 | SAW544 | 544 | 2852126720 | 2720.00 | 62.81 | 400.00 | -1064.52 | -1320.52 | -1576.52 | 参考超额 |
| A-224 | 524288 | 1 | SAW576 | 576 | 3019898880 | 2880.00 | 62.81 | 560.00 | -1224.52 | -1480.52 | -1736.52 | 参考超额 |
| A-225 | 524288 | 2 | FP16 | 2048 | 21474836480 | 20480.00 | 125.62 | 15840.00 | -18887.33 | -19143.33 | -19399.33 | 参考超额 |
| A-226 | 524288 | 2 | Q8_0 | 1088 | 11408506880 | 10880.00 | 125.62 | 6240.00 | -9287.33 | -9543.33 | -9799.33 | 参考超额 |
| A-227 | 524288 | 2 | Turbo3V | 744 | 7801405440 | 7440.00 | 125.62 | 2800.00 | -5847.33 | -6103.33 | -6359.33 | 参考超额 |
| A-228 | 524288 | 2 | Turbo4K3V | 464 | 4865392640 | 4640.00 | 125.62 | 0.00 | -3047.33 | -3303.33 | -3559.33 | 参考超额 |
| A-229 | 524288 | 2 | SAW520 | 520 | 5452595200 | 5200.00 | 125.62 | 560.00 | -3607.33 | -3863.33 | -4119.33 | 参考超额 |
| A-230 | 524288 | 2 | SAW528 | 528 | 5536481280 | 5280.00 | 125.62 | 640.00 | -3687.33 | -3943.33 | -4199.33 | 参考超额 |
| A-231 | 524288 | 2 | SAW544 | 544 | 5704253440 | 5440.00 | 125.62 | 800.00 | -3847.33 | -4103.33 | -4359.33 | 参考超额 |
| A-232 | 524288 | 2 | SAW576 | 576 | 6039797760 | 5760.00 | 125.62 | 1120.00 | -4167.33 | -4423.33 | -4679.33 | 参考超额 |
| A-233 | 524288 | 3 | FP16 | 2048 | 32212254720 | 30720.00 | 188.44 | 23760.00 | -29190.14 | -29446.14 | -29702.14 | 参考超额 |
| A-234 | 524288 | 3 | Q8_0 | 1088 | 17112760320 | 16320.00 | 188.44 | 9360.00 | -14790.14 | -15046.14 | -15302.14 | 参考超额 |
| A-235 | 524288 | 3 | Turbo3V | 744 | 11702108160 | 11160.00 | 188.44 | 4200.00 | -9630.14 | -9886.14 | -10142.14 | 参考超额 |
| A-236 | 524288 | 3 | Turbo4K3V | 464 | 7298088960 | 6960.00 | 188.44 | 0.00 | -5430.14 | -5686.14 | -5942.14 | 参考超额 |
| A-237 | 524288 | 3 | SAW520 | 520 | 8178892800 | 7800.00 | 188.44 | 840.00 | -6270.14 | -6526.14 | -6782.14 | 参考超额 |
| A-238 | 524288 | 3 | SAW528 | 528 | 8304721920 | 7920.00 | 188.44 | 960.00 | -6390.14 | -6646.14 | -6902.14 | 参考超额 |
| A-239 | 524288 | 3 | SAW544 | 544 | 8556380160 | 8160.00 | 188.44 | 1200.00 | -6630.14 | -6886.14 | -7142.14 | 参考超额 |
| A-240 | 524288 | 3 | SAW576 | 576 | 9059696640 | 8640.00 | 188.44 | 1680.00 | -7110.14 | -7366.14 | -7622.14 | 参考超额 |

用法：从实际 `expert_slots` 与已驻留字节替换 W，从 `hipMemGetInfo` 与 allocator ledger 替换 overhead，再从请求长度与真实 slot 数索引本表；不能拿理论的 16 GiB 余量去驱动无界 `hipMalloc`。若 seq 数取 3 是因为 upstream `batch+1`，但只有两个活跃长序列，则非活跃序列只计实际已分配 state/rows，不把第三条长 KV 当已消耗。
### A.2 给定余量下的最大逻辑 token 数（不含页舍入）
| 场景 | 等长seq | 布局 | overhead MiB | KV预算 MiB | 算术上限T/seq | 原生窗口留512输出后prompt | YaRN窗口留512输出后prompt | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A-L001 | 1 | FP16 | 512 | 1655.48 | 84760 | 84248 | 84248 | 须实测并扣页/峰值 |
| A-L002 | 1 | FP16 | 768 | 1399.48 | 71653 | 71141 | 71141 | 须实测并扣页/峰值 |
| A-L003 | 1 | FP16 | 1024 | 1143.48 | 58546 | 58034 | 58034 | 须实测并扣页/峰值 |
| A-L004 | 1 | Q8_0 | 512 | 1655.48 | 159549 | 159037 | 159037 | 须实测并扣页/峰值 |
| A-L005 | 1 | Q8_0 | 768 | 1399.48 | 134877 | 134365 | 134365 | 须实测并扣页/峰值 |
| A-L006 | 1 | Q8_0 | 1024 | 1143.48 | 110205 | 109693 | 109693 | 须实测并扣页/峰值 |
| A-L007 | 1 | Turbo3V | 512 | 1655.48 | 233320 | 232808 | 232808 | 须实测并扣页/峰值 |
| A-L008 | 1 | Turbo3V | 768 | 1399.48 | 197240 | 196728 | 196728 | 须实测并扣页/峰值 |
| A-L009 | 1 | Turbo3V | 1024 | 1143.48 | 161160 | 160648 | 160648 | 须实测并扣页/峰值 |
| A-L010 | 1 | Turbo4K3V | 512 | 1655.48 | 374116 | 261632 | 373604 | 须实测并扣页/峰值 |
| A-L011 | 1 | Turbo4K3V | 768 | 1399.48 | 316264 | 261632 | 315752 | 须实测并扣页/峰值 |
| A-L012 | 1 | Turbo4K3V | 1024 | 1143.48 | 258411 | 257899 | 257899 | 须实测并扣页/峰值 |
| A-L013 | 1 | SAW520 | 512 | 1655.48 | 333827 | 261632 | 333315 | 须实测并扣页/峰值 |
| A-L014 | 1 | SAW520 | 768 | 1399.48 | 282205 | 261632 | 281693 | 须实测并扣页/峰值 |
| A-L015 | 1 | SAW520 | 1024 | 1143.48 | 230582 | 230070 | 230070 | 须实测并扣页/峰值 |
| A-L016 | 1 | SAW528 | 512 | 1655.48 | 328769 | 261632 | 328257 | 须实测并扣页/峰值 |
| A-L017 | 1 | SAW528 | 768 | 1399.48 | 277929 | 261632 | 277417 | 须实测并扣页/峰值 |
| A-L018 | 1 | SAW528 | 1024 | 1143.48 | 227089 | 226577 | 226577 | 须实测并扣页/峰值 |
| A-L019 | 1 | SAW544 | 512 | 1655.48 | 319099 | 261632 | 318587 | 须实测并扣页/峰值 |
| A-L020 | 1 | SAW544 | 768 | 1399.48 | 269754 | 261632 | 269242 | 须实测并扣页/峰值 |
| A-L021 | 1 | SAW544 | 1024 | 1143.48 | 220410 | 219898 | 219898 | 须实测并扣页/峰值 |
| A-L022 | 1 | SAW576 | 512 | 1655.48 | 301371 | 261632 | 300859 | 须实测并扣页/峰值 |
| A-L023 | 1 | SAW576 | 768 | 1399.48 | 254768 | 254256 | 254256 | 须实测并扣页/峰值 |
| A-L024 | 1 | SAW576 | 1024 | 1143.48 | 208165 | 207653 | 207653 | 须实测并扣页/峰值 |
| A-L025 | 2 | FP16 | 512 | 1592.67 | 40772 | 40260 | 40260 | 须实测并扣页/峰值 |
| A-L026 | 2 | FP16 | 768 | 1336.67 | 34218 | 33706 | 33706 | 须实测并扣页/峰值 |
| A-L027 | 2 | FP16 | 1024 | 1080.67 | 27665 | 27153 | 27153 | 须实测并扣页/峰值 |
| A-L028 | 2 | Q8_0 | 512 | 1592.67 | 76748 | 76236 | 76236 | 须实测并扣页/峰值 |
| A-L029 | 2 | Q8_0 | 768 | 1336.67 | 64411 | 63899 | 63899 | 须实测并扣页/峰值 |
| A-L030 | 2 | Q8_0 | 1024 | 1080.67 | 52075 | 51563 | 51563 | 须实测并扣页/峰值 |
| A-L031 | 2 | Turbo3V | 512 | 1592.67 | 112233 | 111721 | 111721 | 须实测并扣页/峰值 |
| A-L032 | 2 | Turbo3V | 768 | 1336.67 | 94193 | 93681 | 93681 | 须实测并扣页/峰值 |
| A-L033 | 2 | Turbo3V | 1024 | 1080.67 | 76153 | 75641 | 75641 | 须实测并扣页/峰值 |
| A-L034 | 2 | Turbo4K3V | 512 | 1592.67 | 179961 | 179449 | 179449 | 须实测并扣页/峰值 |
| A-L035 | 2 | Turbo4K3V | 768 | 1336.67 | 151034 | 150522 | 150522 | 须实测并扣页/峰值 |
| A-L036 | 2 | Turbo4K3V | 1024 | 1080.67 | 122108 | 121596 | 121596 | 须实测并扣页/峰值 |
| A-L037 | 2 | SAW520 | 512 | 1592.67 | 160580 | 160068 | 160068 | 须实测并扣页/峰值 |
| A-L038 | 2 | SAW520 | 768 | 1336.67 | 134769 | 134257 | 134257 | 须实测并扣页/峰值 |
| A-L039 | 2 | SAW520 | 1024 | 1080.67 | 108958 | 108446 | 108446 | 须实测并扣页/峰值 |
| A-L040 | 2 | SAW528 | 512 | 1592.67 | 158147 | 157635 | 157635 | 须实测并扣页/峰值 |
| A-L041 | 2 | SAW528 | 768 | 1336.67 | 132727 | 132215 | 132215 | 须实测并扣页/峰值 |
| A-L042 | 2 | SAW528 | 1024 | 1080.67 | 107307 | 106795 | 106795 | 须实测并扣页/峰值 |
| A-L043 | 2 | SAW544 | 512 | 1592.67 | 153496 | 152984 | 152984 | 须实测并扣页/峰值 |
| A-L044 | 2 | SAW544 | 768 | 1336.67 | 128823 | 128311 | 128311 | 须实测并扣页/峰值 |
| A-L045 | 2 | SAW544 | 1024 | 1080.67 | 104151 | 103639 | 103639 | 须实测并扣页/峰值 |
| A-L046 | 2 | SAW576 | 512 | 1592.67 | 144968 | 144456 | 144456 | 须实测并扣页/峰值 |
| A-L047 | 2 | SAW576 | 768 | 1336.67 | 121666 | 121154 | 121154 | 须实测并扣页/峰值 |
| A-L048 | 2 | SAW576 | 1024 | 1080.67 | 98365 | 97853 | 97853 | 须实测并扣页/峰值 |
| A-L049 | 3 | FP16 | 512 | 1529.86 | 26109 | 25597 | 25597 | 须实测并扣页/峰值 |
| A-L050 | 3 | FP16 | 768 | 1273.86 | 21740 | 21228 | 21228 | 须实测并扣页/峰值 |
| A-L051 | 3 | FP16 | 1024 | 1017.86 | 17371 | 16859 | 16859 | 须实测并扣页/峰值 |
| A-L052 | 3 | Q8_0 | 512 | 1529.86 | 49147 | 48635 | 48635 | 须实测并扣页/峰值 |
| A-L053 | 3 | Q8_0 | 768 | 1273.86 | 40923 | 40411 | 40411 | 须实测并扣页/峰值 |
| A-L054 | 3 | Q8_0 | 1024 | 1017.86 | 32699 | 32187 | 32187 | 须实测并扣页/峰值 |
| A-L055 | 3 | Turbo3V | 512 | 1529.86 | 71871 | 71359 | 71359 | 须实测并扣页/峰值 |
| A-L056 | 3 | Turbo3V | 768 | 1273.86 | 59844 | 59332 | 59332 | 须实测并扣页/峰值 |
| A-L057 | 3 | Turbo3V | 1024 | 1017.86 | 47818 | 47306 | 47306 | 须实测并扣页/峰值 |
| A-L058 | 3 | Turbo4K3V | 512 | 1529.86 | 115242 | 114730 | 114730 | 须实测并扣页/峰值 |
| A-L059 | 3 | Turbo4K3V | 768 | 1273.86 | 95958 | 95446 | 95446 | 须实测并扣页/峰值 |
| A-L060 | 3 | Turbo4K3V | 1024 | 1017.86 | 76674 | 76162 | 76162 | 须实测并扣页/峰值 |
| A-L061 | 3 | SAW520 | 512 | 1529.86 | 102831 | 102319 | 102319 | 须实测并扣页/峰值 |
| A-L062 | 3 | SAW520 | 768 | 1273.86 | 85624 | 85112 | 85112 | 须实测并扣页/峰值 |
| A-L063 | 3 | SAW520 | 1024 | 1017.86 | 68416 | 67904 | 67904 | 须实测并扣页/峰值 |
| A-L064 | 3 | SAW528 | 512 | 1529.86 | 101273 | 100761 | 100761 | 须实测并扣页/峰值 |
| A-L065 | 3 | SAW528 | 768 | 1273.86 | 84326 | 83814 | 83814 | 须实测并扣页/峰值 |
| A-L066 | 3 | SAW528 | 1024 | 1017.86 | 67380 | 66868 | 66868 | 须实测并扣页/峰值 |
| A-L067 | 3 | SAW544 | 512 | 1529.86 | 98295 | 97783 | 97783 | 须实测并扣页/峰值 |
| A-L068 | 3 | SAW544 | 768 | 1273.86 | 81846 | 81334 | 81334 | 须实测并扣页/峰值 |
| A-L069 | 3 | SAW544 | 1024 | 1017.86 | 65398 | 64886 | 64886 | 须实测并扣页/峰值 |
| A-L070 | 3 | SAW576 | 512 | 1529.86 | 92834 | 92322 | 92322 | 须实测并扣页/峰值 |
| A-L071 | 3 | SAW576 | 768 | 1273.86 | 77299 | 76787 | 76787 | 须实测并扣页/峰值 |
| A-L072 | 3 | SAW576 | 1024 | 1017.86 | 61765 | 61253 | 61253 | 须实测并扣页/峰值 |

## 附录 B：稠密 decode 带宽下界 [C]
每个输出 token，假设每个 Full layer 的全部 KV payload 只从 DRAM 读一次；不含权重、GDN、cache miss、计算或调度。`复用1` 为理想 GQA 复用，`复用2` 为两次重复读取，`复用8` 为 8 个 Q head 各读一次的极端对照。实际 bytes 可能因 L2、缓存行、scale reuse 和 tile schedule 不同；这仅是带宽模型。512 GB/s 是理论物理带宽，65%/35% 是敏感性假设，不是测得效率。两路并发只需按各自 T 加总 payload，不能直接套单流 TPOT。
| 场景 | T | 布局 | 重复读取倍数 | read bytes/step | read MiB | 512 GB/s ms | 65% BW ms | 35% BW ms | 仅KV 65%上界tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-001 | 8192 | FP16 | 1 | 167772160 | 160.00 | 0.328 | 0.504 | 0.936 | 1983.64 |
| B-002 | 8192 | FP16 | 2 | 335544320 | 320.00 | 0.655 | 1.008 | 1.872 | 991.82 |
| B-003 | 8192 | FP16 | 8 | 1342177280 | 1280.00 | 2.621 | 4.033 | 7.490 | 247.96 |
| B-004 | 8192 | Q8_0 | 1 | 89128960 | 85.00 | 0.174 | 0.268 | 0.497 | 3733.92 |
| B-005 | 8192 | Q8_0 | 2 | 178257920 | 170.00 | 0.348 | 0.536 | 0.995 | 1866.96 |
| B-006 | 8192 | Q8_0 | 8 | 713031680 | 680.00 | 1.393 | 2.143 | 3.979 | 466.74 |
| B-007 | 8192 | Turbo3V | 1 | 60948480 | 58.12 | 0.119 | 0.183 | 0.340 | 5460.35 |
| B-008 | 8192 | Turbo3V | 2 | 121896960 | 116.25 | 0.238 | 0.366 | 0.680 | 2730.17 |
| B-009 | 8192 | Turbo3V | 8 | 487587840 | 465.00 | 0.952 | 1.465 | 2.721 | 682.54 |
| B-010 | 8192 | Turbo4K3V | 1 | 38010880 | 36.25 | 0.074 | 0.114 | 0.212 | 8755.39 |
| B-011 | 8192 | Turbo4K3V | 2 | 76021760 | 72.50 | 0.148 | 0.228 | 0.424 | 4377.69 |
| B-012 | 8192 | Turbo4K3V | 8 | 304087040 | 290.00 | 0.594 | 0.914 | 1.697 | 1094.42 |
| B-013 | 8192 | SAW520 | 1 | 42598400 | 40.62 | 0.083 | 0.128 | 0.238 | 7812.50 |
| B-014 | 8192 | SAW520 | 2 | 85196800 | 81.25 | 0.166 | 0.256 | 0.475 | 3906.25 |
| B-015 | 8192 | SAW520 | 8 | 340787200 | 325.00 | 0.666 | 1.024 | 1.902 | 976.56 |
| B-016 | 8192 | SAW528 | 1 | 43253760 | 41.25 | 0.084 | 0.130 | 0.241 | 7694.13 |
| B-017 | 8192 | SAW528 | 2 | 86507520 | 82.50 | 0.169 | 0.260 | 0.483 | 3847.06 |
| B-018 | 8192 | SAW528 | 8 | 346030080 | 330.00 | 0.676 | 1.040 | 1.931 | 961.77 |
| B-019 | 8192 | SAW544 | 1 | 44564480 | 42.50 | 0.087 | 0.134 | 0.249 | 7467.83 |
| B-020 | 8192 | SAW544 | 2 | 89128960 | 85.00 | 0.174 | 0.268 | 0.497 | 3733.92 |
| B-021 | 8192 | SAW544 | 8 | 356515840 | 340.00 | 0.696 | 1.071 | 1.989 | 933.48 |
| B-022 | 8192 | SAW576 | 1 | 47185920 | 45.00 | 0.092 | 0.142 | 0.263 | 7052.95 |
| B-023 | 8192 | SAW576 | 2 | 94371840 | 90.00 | 0.184 | 0.284 | 0.527 | 3526.48 |
| B-024 | 8192 | SAW576 | 8 | 377487360 | 360.00 | 0.737 | 1.134 | 2.107 | 881.62 |
| B-025 | 16384 | FP16 | 1 | 335544320 | 320.00 | 0.655 | 1.008 | 1.872 | 991.82 |
| B-026 | 16384 | FP16 | 2 | 671088640 | 640.00 | 1.311 | 2.016 | 3.745 | 495.91 |
| B-027 | 16384 | FP16 | 8 | 2684354560 | 2560.00 | 5.243 | 8.066 | 14.980 | 123.98 |
| B-028 | 16384 | Q8_0 | 1 | 178257920 | 170.00 | 0.348 | 0.536 | 0.995 | 1866.96 |
| B-029 | 16384 | Q8_0 | 2 | 356515840 | 340.00 | 0.696 | 1.071 | 1.989 | 933.48 |
| B-030 | 16384 | Q8_0 | 8 | 1426063360 | 1360.00 | 2.785 | 4.285 | 7.958 | 233.37 |
| B-031 | 16384 | Turbo3V | 1 | 121896960 | 116.25 | 0.238 | 0.366 | 0.680 | 2730.17 |
| B-032 | 16384 | Turbo3V | 2 | 243793920 | 232.50 | 0.476 | 0.733 | 1.360 | 1365.09 |
| B-033 | 16384 | Turbo3V | 8 | 975175680 | 930.00 | 1.905 | 2.930 | 5.442 | 341.27 |
| B-034 | 16384 | Turbo4K3V | 1 | 76021760 | 72.50 | 0.148 | 0.228 | 0.424 | 4377.69 |
| B-035 | 16384 | Turbo4K3V | 2 | 152043520 | 145.00 | 0.297 | 0.457 | 0.848 | 2188.85 |
| B-036 | 16384 | Turbo4K3V | 8 | 608174080 | 580.00 | 1.188 | 1.827 | 3.394 | 547.21 |
| B-037 | 16384 | SAW520 | 1 | 85196800 | 81.25 | 0.166 | 0.256 | 0.475 | 3906.25 |
| B-038 | 16384 | SAW520 | 2 | 170393600 | 162.50 | 0.333 | 0.512 | 0.951 | 1953.12 |
| B-039 | 16384 | SAW520 | 8 | 681574400 | 650.00 | 1.331 | 2.048 | 3.803 | 488.28 |
| B-040 | 16384 | SAW528 | 1 | 86507520 | 82.50 | 0.169 | 0.260 | 0.483 | 3847.06 |
| B-041 | 16384 | SAW528 | 2 | 173015040 | 165.00 | 0.338 | 0.520 | 0.965 | 1923.53 |
| B-042 | 16384 | SAW528 | 8 | 692060160 | 660.00 | 1.352 | 2.080 | 3.862 | 480.88 |
| B-043 | 16384 | SAW544 | 1 | 89128960 | 85.00 | 0.174 | 0.268 | 0.497 | 3733.92 |
| B-044 | 16384 | SAW544 | 2 | 178257920 | 170.00 | 0.348 | 0.536 | 0.995 | 1866.96 |
| B-045 | 16384 | SAW544 | 8 | 713031680 | 680.00 | 1.393 | 2.143 | 3.979 | 466.74 |
| B-046 | 16384 | SAW576 | 1 | 94371840 | 90.00 | 0.184 | 0.284 | 0.527 | 3526.48 |
| B-047 | 16384 | SAW576 | 2 | 188743680 | 180.00 | 0.369 | 0.567 | 1.053 | 1763.24 |
| B-048 | 16384 | SAW576 | 8 | 754974720 | 720.00 | 1.475 | 2.269 | 4.213 | 440.81 |
| B-049 | 32768 | FP16 | 1 | 671088640 | 640.00 | 1.311 | 2.016 | 3.745 | 495.91 |
| B-050 | 32768 | FP16 | 2 | 1342177280 | 1280.00 | 2.621 | 4.033 | 7.490 | 247.96 |
| B-051 | 32768 | FP16 | 8 | 5368709120 | 5120.00 | 10.486 | 16.132 | 29.959 | 61.99 |
| B-052 | 32768 | Q8_0 | 1 | 356515840 | 340.00 | 0.696 | 1.071 | 1.989 | 933.48 |
| B-053 | 32768 | Q8_0 | 2 | 713031680 | 680.00 | 1.393 | 2.143 | 3.979 | 466.74 |
| B-054 | 32768 | Q8_0 | 8 | 2852126720 | 2720.00 | 5.571 | 8.570 | 15.916 | 116.68 |
| B-055 | 32768 | Turbo3V | 1 | 243793920 | 232.50 | 0.476 | 0.733 | 1.360 | 1365.09 |
| B-056 | 32768 | Turbo3V | 2 | 487587840 | 465.00 | 0.952 | 1.465 | 2.721 | 682.54 |
| B-057 | 32768 | Turbo3V | 8 | 1950351360 | 1860.00 | 3.809 | 5.860 | 10.884 | 170.64 |
| B-058 | 32768 | Turbo4K3V | 1 | 152043520 | 145.00 | 0.297 | 0.457 | 0.848 | 2188.85 |
| B-059 | 32768 | Turbo4K3V | 2 | 304087040 | 290.00 | 0.594 | 0.914 | 1.697 | 1094.42 |
| B-060 | 32768 | Turbo4K3V | 8 | 1216348160 | 1160.00 | 2.376 | 3.655 | 6.788 | 273.61 |
| B-061 | 32768 | SAW520 | 1 | 170393600 | 162.50 | 0.333 | 0.512 | 0.951 | 1953.12 |
| B-062 | 32768 | SAW520 | 2 | 340787200 | 325.00 | 0.666 | 1.024 | 1.902 | 976.56 |
| B-063 | 32768 | SAW520 | 8 | 1363148800 | 1300.00 | 2.662 | 4.096 | 7.607 | 244.14 |
| B-064 | 32768 | SAW528 | 1 | 173015040 | 165.00 | 0.338 | 0.520 | 0.965 | 1923.53 |
| B-065 | 32768 | SAW528 | 2 | 346030080 | 330.00 | 0.676 | 1.040 | 1.931 | 961.77 |
| B-066 | 32768 | SAW528 | 8 | 1384120320 | 1320.00 | 2.703 | 4.159 | 7.724 | 240.44 |
| B-067 | 32768 | SAW544 | 1 | 178257920 | 170.00 | 0.348 | 0.536 | 0.995 | 1866.96 |
| B-068 | 32768 | SAW544 | 2 | 356515840 | 340.00 | 0.696 | 1.071 | 1.989 | 933.48 |
| B-069 | 32768 | SAW544 | 8 | 1426063360 | 1360.00 | 2.785 | 4.285 | 7.958 | 233.37 |
| B-070 | 32768 | SAW576 | 1 | 188743680 | 180.00 | 0.369 | 0.567 | 1.053 | 1763.24 |
| B-071 | 32768 | SAW576 | 2 | 377487360 | 360.00 | 0.737 | 1.134 | 2.107 | 881.62 |
| B-072 | 32768 | SAW576 | 8 | 1509949440 | 1440.00 | 2.949 | 4.537 | 8.426 | 220.40 |
| B-073 | 65536 | FP16 | 1 | 1342177280 | 1280.00 | 2.621 | 4.033 | 7.490 | 247.96 |
| B-074 | 65536 | FP16 | 2 | 2684354560 | 2560.00 | 5.243 | 8.066 | 14.980 | 123.98 |
| B-075 | 65536 | FP16 | 8 | 10737418240 | 10240.00 | 20.972 | 32.264 | 59.919 | 30.99 |
| B-076 | 65536 | Q8_0 | 1 | 713031680 | 680.00 | 1.393 | 2.143 | 3.979 | 466.74 |
| B-077 | 65536 | Q8_0 | 2 | 1426063360 | 1360.00 | 2.785 | 4.285 | 7.958 | 233.37 |
| B-078 | 65536 | Q8_0 | 8 | 5704253440 | 5440.00 | 11.141 | 17.140 | 31.832 | 58.34 |
| B-079 | 65536 | Turbo3V | 1 | 487587840 | 465.00 | 0.952 | 1.465 | 2.721 | 682.54 |
| B-080 | 65536 | Turbo3V | 2 | 975175680 | 930.00 | 1.905 | 2.930 | 5.442 | 341.27 |
| B-081 | 65536 | Turbo3V | 8 | 3900702720 | 3720.00 | 7.619 | 11.721 | 21.767 | 85.32 |
| B-082 | 65536 | Turbo4K3V | 1 | 304087040 | 290.00 | 0.594 | 0.914 | 1.697 | 1094.42 |
| B-083 | 65536 | Turbo4K3V | 2 | 608174080 | 580.00 | 1.188 | 1.827 | 3.394 | 547.21 |
| B-084 | 65536 | Turbo4K3V | 8 | 2432696320 | 2320.00 | 4.751 | 7.310 | 13.575 | 136.80 |
| B-085 | 65536 | SAW520 | 1 | 340787200 | 325.00 | 0.666 | 1.024 | 1.902 | 976.56 |
| B-086 | 65536 | SAW520 | 2 | 681574400 | 650.00 | 1.331 | 2.048 | 3.803 | 488.28 |
| B-087 | 65536 | SAW520 | 8 | 2726297600 | 2600.00 | 5.325 | 8.192 | 15.214 | 122.07 |
| B-088 | 65536 | SAW528 | 1 | 346030080 | 330.00 | 0.676 | 1.040 | 1.931 | 961.77 |
| B-089 | 65536 | SAW528 | 2 | 692060160 | 660.00 | 1.352 | 2.080 | 3.862 | 480.88 |
| B-090 | 65536 | SAW528 | 8 | 2768240640 | 2640.00 | 5.407 | 8.318 | 15.448 | 120.22 |
| B-091 | 65536 | SAW544 | 1 | 356515840 | 340.00 | 0.696 | 1.071 | 1.989 | 933.48 |
| B-092 | 65536 | SAW544 | 2 | 713031680 | 680.00 | 1.393 | 2.143 | 3.979 | 466.74 |
| B-093 | 65536 | SAW544 | 8 | 2852126720 | 2720.00 | 5.571 | 8.570 | 15.916 | 116.68 |
| B-094 | 65536 | SAW576 | 1 | 377487360 | 360.00 | 0.737 | 1.134 | 2.107 | 881.62 |
| B-095 | 65536 | SAW576 | 2 | 754974720 | 720.00 | 1.475 | 2.269 | 4.213 | 440.81 |
| B-096 | 65536 | SAW576 | 8 | 3019898880 | 2880.00 | 5.898 | 9.074 | 16.852 | 110.20 |
| B-097 | 98304 | FP16 | 1 | 2013265920 | 1920.00 | 3.932 | 6.049 | 11.235 | 165.30 |
| B-098 | 98304 | FP16 | 2 | 4026531840 | 3840.00 | 7.864 | 12.099 | 22.469 | 82.65 |
| B-099 | 98304 | FP16 | 8 | 16106127360 | 15360.00 | 31.457 | 48.396 | 89.878 | 20.66 |
| B-100 | 98304 | Q8_0 | 1 | 1069547520 | 1020.00 | 2.089 | 3.214 | 5.968 | 311.16 |
| B-101 | 98304 | Q8_0 | 2 | 2139095040 | 2040.00 | 4.178 | 6.428 | 11.937 | 155.58 |
| B-102 | 98304 | Q8_0 | 8 | 8556380160 | 8160.00 | 16.712 | 25.710 | 47.748 | 38.89 |
| B-103 | 98304 | Turbo3V | 1 | 731381760 | 697.50 | 1.428 | 2.198 | 4.081 | 455.03 |
| B-104 | 98304 | Turbo3V | 2 | 1462763520 | 1395.00 | 2.857 | 4.395 | 8.163 | 227.51 |
| B-105 | 98304 | Turbo3V | 8 | 5851054080 | 5580.00 | 11.428 | 17.581 | 32.651 | 56.88 |
| B-106 | 98304 | Turbo4K3V | 1 | 456130560 | 435.00 | 0.891 | 1.371 | 2.545 | 729.62 |
| B-107 | 98304 | Turbo4K3V | 2 | 912261120 | 870.00 | 1.782 | 2.741 | 5.091 | 364.81 |
| B-108 | 98304 | Turbo4K3V | 8 | 3649044480 | 3480.00 | 7.127 | 10.965 | 20.363 | 91.20 |
| B-109 | 98304 | SAW520 | 1 | 511180800 | 487.50 | 0.998 | 1.536 | 2.853 | 651.04 |
| B-110 | 98304 | SAW520 | 2 | 1022361600 | 975.00 | 1.997 | 3.072 | 5.705 | 325.52 |
| B-111 | 98304 | SAW520 | 8 | 4089446400 | 3900.00 | 7.987 | 12.288 | 22.821 | 81.38 |
| B-112 | 98304 | SAW528 | 1 | 519045120 | 495.00 | 1.014 | 1.560 | 2.896 | 641.18 |
| B-113 | 98304 | SAW528 | 2 | 1038090240 | 990.00 | 2.028 | 3.119 | 5.793 | 320.59 |
| B-114 | 98304 | SAW528 | 8 | 4152360960 | 3960.00 | 8.110 | 12.477 | 23.172 | 80.15 |
| B-115 | 98304 | SAW544 | 1 | 534773760 | 510.00 | 1.044 | 1.607 | 2.984 | 622.32 |
| B-116 | 98304 | SAW544 | 2 | 1069547520 | 1020.00 | 2.089 | 3.214 | 5.968 | 311.16 |
| B-117 | 98304 | SAW544 | 8 | 4278190080 | 4080.00 | 8.356 | 12.855 | 23.874 | 77.79 |
| B-118 | 98304 | SAW576 | 1 | 566231040 | 540.00 | 1.106 | 1.701 | 3.160 | 587.75 |
| B-119 | 98304 | SAW576 | 2 | 1132462080 | 1080.00 | 2.212 | 3.403 | 6.320 | 293.87 |
| B-120 | 98304 | SAW576 | 8 | 4529848320 | 4320.00 | 8.847 | 13.611 | 25.278 | 73.47 |
| B-121 | 131072 | FP16 | 1 | 2684354560 | 2560.00 | 5.243 | 8.066 | 14.980 | 123.98 |
| B-122 | 131072 | FP16 | 2 | 5368709120 | 5120.00 | 10.486 | 16.132 | 29.959 | 61.99 |
| B-123 | 131072 | FP16 | 8 | 21474836480 | 20480.00 | 41.943 | 64.528 | 119.837 | 15.50 |
| B-124 | 131072 | Q8_0 | 1 | 1426063360 | 1360.00 | 2.785 | 4.285 | 7.958 | 233.37 |
| B-125 | 131072 | Q8_0 | 2 | 2852126720 | 2720.00 | 5.571 | 8.570 | 15.916 | 116.68 |
| B-126 | 131072 | Q8_0 | 8 | 11408506880 | 10880.00 | 22.282 | 34.280 | 63.664 | 29.17 |
| B-127 | 131072 | Turbo3V | 1 | 975175680 | 930.00 | 1.905 | 2.930 | 5.442 | 341.27 |
| B-128 | 131072 | Turbo3V | 2 | 1950351360 | 1860.00 | 3.809 | 5.860 | 10.884 | 170.64 |
| B-129 | 131072 | Turbo3V | 8 | 7801405440 | 7440.00 | 15.237 | 23.442 | 43.535 | 42.66 |
| B-130 | 131072 | Turbo4K3V | 1 | 608174080 | 580.00 | 1.188 | 1.827 | 3.394 | 547.21 |
| B-131 | 131072 | Turbo4K3V | 2 | 1216348160 | 1160.00 | 2.376 | 3.655 | 6.788 | 273.61 |
| B-132 | 131072 | Turbo4K3V | 8 | 4865392640 | 4640.00 | 9.503 | 14.620 | 27.151 | 68.40 |
| B-133 | 131072 | SAW520 | 1 | 681574400 | 650.00 | 1.331 | 2.048 | 3.803 | 488.28 |
| B-134 | 131072 | SAW520 | 2 | 1363148800 | 1300.00 | 2.662 | 4.096 | 7.607 | 244.14 |
| B-135 | 131072 | SAW520 | 8 | 5452595200 | 5200.00 | 10.650 | 16.384 | 30.427 | 61.04 |
| B-136 | 131072 | SAW528 | 1 | 692060160 | 660.00 | 1.352 | 2.080 | 3.862 | 480.88 |
| B-137 | 131072 | SAW528 | 2 | 1384120320 | 1320.00 | 2.703 | 4.159 | 7.724 | 240.44 |
| B-138 | 131072 | SAW528 | 8 | 5536481280 | 5280.00 | 10.813 | 16.636 | 30.896 | 60.11 |
| B-139 | 131072 | SAW544 | 1 | 713031680 | 680.00 | 1.393 | 2.143 | 3.979 | 466.74 |
| B-140 | 131072 | SAW544 | 2 | 1426063360 | 1360.00 | 2.785 | 4.285 | 7.958 | 233.37 |
| B-141 | 131072 | SAW544 | 8 | 5704253440 | 5440.00 | 11.141 | 17.140 | 31.832 | 58.34 |
| B-142 | 131072 | SAW576 | 1 | 754974720 | 720.00 | 1.475 | 2.269 | 4.213 | 440.81 |
| B-143 | 131072 | SAW576 | 2 | 1509949440 | 1440.00 | 2.949 | 4.537 | 8.426 | 220.40 |
| B-144 | 131072 | SAW576 | 8 | 6039797760 | 5760.00 | 11.796 | 18.148 | 33.704 | 55.10 |
| B-145 | 196608 | FP16 | 1 | 4026531840 | 3840.00 | 7.864 | 12.099 | 22.469 | 82.65 |
| B-146 | 196608 | FP16 | 2 | 8053063680 | 7680.00 | 15.729 | 24.198 | 44.939 | 41.33 |
| B-147 | 196608 | FP16 | 8 | 32212254720 | 30720.00 | 62.915 | 96.792 | 179.756 | 10.33 |
| B-148 | 196608 | Q8_0 | 1 | 2139095040 | 2040.00 | 4.178 | 6.428 | 11.937 | 155.58 |
| B-149 | 196608 | Q8_0 | 2 | 4278190080 | 4080.00 | 8.356 | 12.855 | 23.874 | 77.79 |
| B-150 | 196608 | Q8_0 | 8 | 17112760320 | 16320.00 | 33.423 | 51.421 | 95.495 | 19.45 |
| B-151 | 196608 | Turbo3V | 1 | 1462763520 | 1395.00 | 2.857 | 4.395 | 8.163 | 227.51 |
| B-152 | 196608 | Turbo3V | 2 | 2925527040 | 2790.00 | 5.714 | 8.791 | 16.325 | 113.76 |
| B-153 | 196608 | Turbo3V | 8 | 11702108160 | 11160.00 | 22.856 | 35.163 | 65.302 | 28.44 |
| B-154 | 196608 | Turbo4K3V | 1 | 912261120 | 870.00 | 1.782 | 2.741 | 5.091 | 364.81 |
| B-155 | 196608 | Turbo4K3V | 2 | 1824522240 | 1740.00 | 3.564 | 5.482 | 10.181 | 182.40 |
| B-156 | 196608 | Turbo4K3V | 8 | 7298088960 | 6960.00 | 14.254 | 21.929 | 40.726 | 45.60 |
| B-157 | 196608 | SAW520 | 1 | 1022361600 | 975.00 | 1.997 | 3.072 | 5.705 | 325.52 |
| B-158 | 196608 | SAW520 | 2 | 2044723200 | 1950.00 | 3.994 | 6.144 | 11.410 | 162.76 |
| B-159 | 196608 | SAW520 | 8 | 8178892800 | 7800.00 | 15.974 | 24.576 | 45.641 | 40.69 |
| B-160 | 196608 | SAW528 | 1 | 1038090240 | 990.00 | 2.028 | 3.119 | 5.793 | 320.59 |
| B-161 | 196608 | SAW528 | 2 | 2076180480 | 1980.00 | 4.055 | 6.239 | 11.586 | 160.29 |
| B-162 | 196608 | SAW528 | 8 | 8304721920 | 7920.00 | 16.220 | 24.954 | 46.343 | 40.07 |
| B-163 | 196608 | SAW544 | 1 | 1069547520 | 1020.00 | 2.089 | 3.214 | 5.968 | 311.16 |
| B-164 | 196608 | SAW544 | 2 | 2139095040 | 2040.00 | 4.178 | 6.428 | 11.937 | 155.58 |
| B-165 | 196608 | SAW544 | 8 | 8556380160 | 8160.00 | 16.712 | 25.710 | 47.748 | 38.89 |
| B-166 | 196608 | SAW576 | 1 | 1132462080 | 1080.00 | 2.212 | 3.403 | 6.320 | 293.87 |
| B-167 | 196608 | SAW576 | 2 | 2264924160 | 2160.00 | 4.424 | 6.806 | 12.639 | 146.94 |
| B-168 | 196608 | SAW576 | 8 | 9059696640 | 8640.00 | 17.695 | 27.223 | 50.556 | 36.73 |
| B-169 | 262144 | FP16 | 1 | 5368709120 | 5120.00 | 10.486 | 16.132 | 29.959 | 61.99 |
| B-170 | 262144 | FP16 | 2 | 10737418240 | 10240.00 | 20.972 | 32.264 | 59.919 | 30.99 |
| B-171 | 262144 | FP16 | 8 | 42949672960 | 40960.00 | 83.886 | 129.056 | 239.675 | 7.75 |
| B-172 | 262144 | Q8_0 | 1 | 2852126720 | 2720.00 | 5.571 | 8.570 | 15.916 | 116.68 |
| B-173 | 262144 | Q8_0 | 2 | 5704253440 | 5440.00 | 11.141 | 17.140 | 31.832 | 58.34 |
| B-174 | 262144 | Q8_0 | 8 | 22817013760 | 21760.00 | 44.564 | 68.561 | 127.327 | 14.59 |
| B-175 | 262144 | Turbo3V | 1 | 1950351360 | 1860.00 | 3.809 | 5.860 | 10.884 | 170.64 |
| B-176 | 262144 | Turbo3V | 2 | 3900702720 | 3720.00 | 7.619 | 11.721 | 21.767 | 85.32 |
| B-177 | 262144 | Turbo3V | 8 | 15602810880 | 14880.00 | 30.474 | 46.883 | 87.069 | 21.33 |
| B-178 | 262144 | Turbo4K3V | 1 | 1216348160 | 1160.00 | 2.376 | 3.655 | 6.788 | 273.61 |
| B-179 | 262144 | Turbo4K3V | 2 | 2432696320 | 2320.00 | 4.751 | 7.310 | 13.575 | 136.80 |
| B-180 | 262144 | Turbo4K3V | 8 | 9730785280 | 9280.00 | 19.005 | 29.239 | 54.301 | 34.20 |
| B-181 | 262144 | SAW520 | 1 | 1363148800 | 1300.00 | 2.662 | 4.096 | 7.607 | 244.14 |
| B-182 | 262144 | SAW520 | 2 | 2726297600 | 2600.00 | 5.325 | 8.192 | 15.214 | 122.07 |
| B-183 | 262144 | SAW520 | 8 | 10905190400 | 10400.00 | 21.299 | 32.768 | 60.855 | 30.52 |
| B-184 | 262144 | SAW528 | 1 | 1384120320 | 1320.00 | 2.703 | 4.159 | 7.724 | 240.44 |
| B-185 | 262144 | SAW528 | 2 | 2768240640 | 2640.00 | 5.407 | 8.318 | 15.448 | 120.22 |
| B-186 | 262144 | SAW528 | 8 | 11072962560 | 10560.00 | 21.627 | 33.272 | 61.791 | 30.06 |
| B-187 | 262144 | SAW544 | 1 | 1426063360 | 1360.00 | 2.785 | 4.285 | 7.958 | 233.37 |
| B-188 | 262144 | SAW544 | 2 | 2852126720 | 2720.00 | 5.571 | 8.570 | 15.916 | 116.68 |
| B-189 | 262144 | SAW544 | 8 | 11408506880 | 10880.00 | 22.282 | 34.280 | 63.664 | 29.17 |
| B-190 | 262144 | SAW576 | 1 | 1509949440 | 1440.00 | 2.949 | 4.537 | 8.426 | 220.40 |
| B-191 | 262144 | SAW576 | 2 | 3019898880 | 2880.00 | 5.898 | 9.074 | 16.852 | 110.20 |
| B-192 | 262144 | SAW576 | 8 | 12079595520 | 11520.00 | 23.593 | 36.297 | 67.408 | 27.55 |
| B-193 | 393216 | FP16 | 1 | 8053063680 | 7680.00 | 15.729 | 24.198 | 44.939 | 41.33 |
| B-194 | 393216 | FP16 | 2 | 16106127360 | 15360.00 | 31.457 | 48.396 | 89.878 | 20.66 |
| B-195 | 393216 | FP16 | 8 | 64424509440 | 61440.00 | 125.829 | 193.583 | 359.512 | 5.17 |
| B-196 | 393216 | Q8_0 | 1 | 4278190080 | 4080.00 | 8.356 | 12.855 | 23.874 | 77.79 |
| B-197 | 393216 | Q8_0 | 2 | 8556380160 | 8160.00 | 16.712 | 25.710 | 47.748 | 38.89 |
| B-198 | 393216 | Q8_0 | 8 | 34225520640 | 32640.00 | 66.847 | 102.841 | 190.991 | 9.72 |
| B-199 | 393216 | Turbo3V | 1 | 2925527040 | 2790.00 | 5.714 | 8.791 | 16.325 | 113.76 |
| B-200 | 393216 | Turbo3V | 2 | 5851054080 | 5580.00 | 11.428 | 17.581 | 32.651 | 56.88 |
| B-201 | 393216 | Turbo3V | 8 | 23404216320 | 22320.00 | 45.711 | 70.325 | 130.604 | 14.22 |
| B-202 | 393216 | Turbo4K3V | 1 | 1824522240 | 1740.00 | 3.564 | 5.482 | 10.181 | 182.40 |
| B-203 | 393216 | Turbo4K3V | 2 | 3649044480 | 3480.00 | 7.127 | 10.965 | 20.363 | 91.20 |
| B-204 | 393216 | Turbo4K3V | 8 | 14596177920 | 13920.00 | 28.508 | 43.859 | 81.452 | 22.80 |
| B-205 | 393216 | SAW520 | 1 | 2044723200 | 1950.00 | 3.994 | 6.144 | 11.410 | 162.76 |
| B-206 | 393216 | SAW520 | 2 | 4089446400 | 3900.00 | 7.987 | 12.288 | 22.821 | 81.38 |
| B-207 | 393216 | SAW520 | 8 | 16357785600 | 15600.00 | 31.949 | 49.152 | 91.282 | 20.35 |
| B-208 | 393216 | SAW528 | 1 | 2076180480 | 1980.00 | 4.055 | 6.239 | 11.586 | 160.29 |
| B-209 | 393216 | SAW528 | 2 | 4152360960 | 3960.00 | 8.110 | 12.477 | 23.172 | 80.15 |
| B-210 | 393216 | SAW528 | 8 | 16609443840 | 15840.00 | 32.440 | 49.908 | 92.687 | 20.04 |
| B-211 | 393216 | SAW544 | 1 | 2139095040 | 2040.00 | 4.178 | 6.428 | 11.937 | 155.58 |
| B-212 | 393216 | SAW544 | 2 | 4278190080 | 4080.00 | 8.356 | 12.855 | 23.874 | 77.79 |
| B-213 | 393216 | SAW544 | 8 | 17112760320 | 16320.00 | 33.423 | 51.421 | 95.495 | 19.45 |
| B-214 | 393216 | SAW576 | 1 | 2264924160 | 2160.00 | 4.424 | 6.806 | 12.639 | 146.94 |
| B-215 | 393216 | SAW576 | 2 | 4529848320 | 4320.00 | 8.847 | 13.611 | 25.278 | 73.47 |
| B-216 | 393216 | SAW576 | 8 | 18119393280 | 17280.00 | 35.389 | 54.445 | 101.113 | 18.37 |
| B-217 | 524288 | FP16 | 1 | 10737418240 | 10240.00 | 20.972 | 32.264 | 59.919 | 30.99 |
| B-218 | 524288 | FP16 | 2 | 21474836480 | 20480.00 | 41.943 | 64.528 | 119.837 | 15.50 |
| B-219 | 524288 | FP16 | 8 | 85899345920 | 81920.00 | 167.772 | 258.111 | 479.349 | 3.87 |
| B-220 | 524288 | Q8_0 | 1 | 5704253440 | 5440.00 | 11.141 | 17.140 | 31.832 | 58.34 |
| B-221 | 524288 | Q8_0 | 2 | 11408506880 | 10880.00 | 22.282 | 34.280 | 63.664 | 29.17 |
| B-222 | 524288 | Q8_0 | 8 | 45634027520 | 43520.00 | 89.129 | 137.121 | 254.654 | 7.29 |
| B-223 | 524288 | Turbo3V | 1 | 3900702720 | 3720.00 | 7.619 | 11.721 | 21.767 | 85.32 |
| B-224 | 524288 | Turbo3V | 2 | 7801405440 | 7440.00 | 15.237 | 23.442 | 43.535 | 42.66 |
| B-225 | 524288 | Turbo3V | 8 | 31205621760 | 29760.00 | 60.948 | 93.767 | 174.139 | 10.66 |
| B-226 | 524288 | Turbo4K3V | 1 | 2432696320 | 2320.00 | 4.751 | 7.310 | 13.575 | 136.80 |
| B-227 | 524288 | Turbo4K3V | 2 | 4865392640 | 4640.00 | 9.503 | 14.620 | 27.151 | 68.40 |
| B-228 | 524288 | Turbo4K3V | 8 | 19461570560 | 18560.00 | 38.011 | 58.478 | 108.603 | 17.10 |
| B-229 | 524288 | SAW520 | 1 | 2726297600 | 2600.00 | 5.325 | 8.192 | 15.214 | 122.07 |
| B-230 | 524288 | SAW520 | 2 | 5452595200 | 5200.00 | 10.650 | 16.384 | 30.427 | 61.04 |
| B-231 | 524288 | SAW520 | 8 | 21810380800 | 20800.00 | 42.598 | 65.536 | 121.710 | 15.26 |
| B-232 | 524288 | SAW528 | 1 | 2768240640 | 2640.00 | 5.407 | 8.318 | 15.448 | 120.22 |
| B-233 | 524288 | SAW528 | 2 | 5536481280 | 5280.00 | 10.813 | 16.636 | 30.896 | 60.11 |
| B-234 | 524288 | SAW528 | 8 | 22145925120 | 21120.00 | 43.254 | 66.544 | 123.582 | 15.03 |
| B-235 | 524288 | SAW544 | 1 | 2852126720 | 2720.00 | 5.571 | 8.570 | 15.916 | 116.68 |
| B-236 | 524288 | SAW544 | 2 | 5704253440 | 5440.00 | 11.141 | 17.140 | 31.832 | 58.34 |
| B-237 | 524288 | SAW544 | 8 | 22817013760 | 21760.00 | 44.564 | 68.561 | 127.327 | 14.59 |
| B-238 | 524288 | SAW576 | 1 | 3019898880 | 2880.00 | 5.898 | 9.074 | 16.852 | 110.20 |
| B-239 | 524288 | SAW576 | 2 | 6039797760 | 5760.00 | 11.796 | 18.148 | 33.704 | 55.10 |
| B-240 | 524288 | SAW576 | 8 | 24159191040 | 23040.00 | 47.186 | 72.594 | 134.817 | 13.78 |

实际 `TPOT` 还要加 MoE/专家与 GDN、active refresh、split merge、采样等，带宽下界与计算时间也未必完全串行。使用本表只判定哪类优化在当前长度值得剖析，不把最后一列当端到端速度。
## 附录 C：HachiWare post-seal 预算网格与压缩前峰值 [C]
这是 Sage-specific 候选的容量搜索，不是论文默认 rank。假设 N 已封存 history，M 物理 SCB heads（总20），rank pair 如表，EB 与 active 预算 κ 相同，双 active FP16 bank。每 head EB row=260 B +4 B logical id；每 SCB active K/V=1024 B+4 B id；anchor post-RoPE Q8 K 每 token/head 272 B；tail 固定预留512 token×20 heads×260 B 并加每 head id；选择器 scratch 按 N×(4 B score+4 B id) 的上界候选。因子 FP16，rK+rV 两个 A 与 B；不含页舍入、archive、临时 solver/QR 或 D2H allocation。所有行均保留 anchor auxiliary bytes。这里允许 M=4/8/12/16 与同层 1/2 anchors 作为**容量**候选，是否存在合格同层 anchor 需由 calibration 确认。
`post` = factors+EB+anchor+2 active banks+tail+selector；`native比` / `SAW比` 是 payload 比（不包括 W/运行时）。`host raw` 是完整 FP16 pre-RoPE K/V capture，`seal下界` 假设旧 dense SAW full history 仍在 GPU，加 post 与双 2048-row raw staging（不含 factorization workspace，不能当峰值上界）。`余量post` 和 `余量seal` 使用参考 W、单序列 FP32 GDN、other overhead 768 MiB；host raw 不计入 GPU 余量。余量负时先考虑资源规划，不能直接调低 rank 伪造质量。因子和 anchor 实际可以阶段性释放/复用，因此 seal 计算是指定同时存活场景的 payload 估算，不是普遍必要下界。
### C.1　封存历史 N=16,384 token
| 场景 | M | rK | rV | κ | anchor | factor MiB | EB MiB | anchor MiB | active×2 MiB | tail+sel MiB | post MiB | FP16比 | SAW比 | host raw MiB | seal情景 MiB | 余量post MiB | 余量seal MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-0001 | 4 | 64 | 96 | 1024 | 1 | 5.31 | 4.12 | 4.25 | 8.03 | 2.70 | 24.42 | 13.10 | 3.33 | 64.00 | 121.67 | 1375.06 | 1277.81 |
| C-0002 | 4 | 64 | 96 | 1024 | 2 | 5.31 | 4.12 | 8.50 | 8.03 | 2.70 | 28.67 | 11.16 | 2.83 | 64.00 | 125.92 | 1370.81 | 1273.56 |
| C-0003 | 4 | 64 | 96 | 4096 | 1 | 5.31 | 16.50 | 4.25 | 32.12 | 2.70 | 60.89 | 5.26 | 1.33 | 64.00 | 158.14 | 1338.59 | 1241.34 |
| C-0004 | 4 | 64 | 96 | 4096 | 2 | 5.31 | 16.50 | 8.50 | 32.12 | 2.70 | 65.14 | 4.91 | 1.25 | 64.00 | 162.39 | 1334.34 | 1237.09 |
| C-0005 | 4 | 64 | 96 | 8192 | 1 | 5.31 | 33.00 | 4.25 | 64.25 | 2.70 | 109.52 | 2.92 | 0.74 | 64.00 | 206.77 | 1289.97 | 1192.72 |
| C-0006 | 4 | 64 | 96 | 8192 | 2 | 5.31 | 33.00 | 8.50 | 64.25 | 2.70 | 113.77 | 2.81 | 0.71 | 64.00 | 211.02 | 1285.72 | 1188.47 |
| C-0007 | 4 | 128 | 192 | 1024 | 1 | 10.62 | 4.12 | 4.25 | 8.03 | 2.70 | 29.73 | 10.76 | 2.73 | 64.00 | 126.98 | 1369.75 | 1272.50 |
| C-0008 | 4 | 128 | 192 | 1024 | 2 | 10.62 | 4.12 | 8.50 | 8.03 | 2.70 | 33.98 | 9.42 | 2.39 | 64.00 | 131.23 | 1365.50 | 1268.25 |
| C-0009 | 4 | 128 | 192 | 4096 | 1 | 10.62 | 16.50 | 4.25 | 32.12 | 2.70 | 66.20 | 4.83 | 1.23 | 64.00 | 163.45 | 1333.28 | 1236.03 |
| C-0010 | 4 | 128 | 192 | 4096 | 2 | 10.62 | 16.50 | 8.50 | 32.12 | 2.70 | 70.45 | 4.54 | 1.15 | 64.00 | 167.70 | 1329.03 | 1231.78 |
| C-0011 | 4 | 128 | 192 | 8192 | 1 | 10.62 | 33.00 | 4.25 | 64.25 | 2.70 | 114.83 | 2.79 | 0.71 | 64.00 | 212.08 | 1284.66 | 1187.41 |
| C-0012 | 4 | 128 | 192 | 8192 | 2 | 10.62 | 33.00 | 8.50 | 64.25 | 2.70 | 119.08 | 2.69 | 0.68 | 64.00 | 216.33 | 1280.41 | 1183.16 |
| C-0013 | 4 | 256 | 384 | 1024 | 1 | 21.25 | 4.12 | 4.25 | 8.03 | 2.70 | 40.36 | 7.93 | 2.01 | 64.00 | 137.61 | 1359.13 | 1261.88 |
| C-0014 | 4 | 256 | 384 | 1024 | 2 | 21.25 | 4.12 | 8.50 | 8.03 | 2.70 | 44.61 | 7.17 | 1.82 | 64.00 | 141.86 | 1354.88 | 1257.63 |
| C-0015 | 4 | 256 | 384 | 4096 | 1 | 21.25 | 16.50 | 4.25 | 32.12 | 2.70 | 76.83 | 4.17 | 1.06 | 64.00 | 174.08 | 1322.66 | 1225.41 |
| C-0016 | 4 | 256 | 384 | 4096 | 2 | 21.25 | 16.50 | 8.50 | 32.12 | 2.70 | 81.08 | 3.95 | 1.00 | 64.00 | 178.33 | 1318.41 | 1221.16 |
| C-0017 | 4 | 256 | 384 | 8192 | 1 | 21.25 | 33.00 | 4.25 | 64.25 | 2.70 | 125.45 | 2.55 | 0.65 | 64.00 | 222.70 | 1274.03 | 1176.78 |
| C-0018 | 4 | 256 | 384 | 8192 | 2 | 21.25 | 33.00 | 8.50 | 64.25 | 2.70 | 129.70 | 2.47 | 0.63 | 64.00 | 226.95 | 1269.78 | 1172.53 |
| C-0019 | 4 | 384 | 576 | 1024 | 1 | 31.88 | 4.12 | 4.25 | 8.03 | 2.70 | 50.98 | 6.28 | 1.59 | 64.00 | 148.23 | 1348.50 | 1251.25 |
| C-0020 | 4 | 384 | 576 | 1024 | 2 | 31.88 | 4.12 | 8.50 | 8.03 | 2.70 | 55.23 | 5.79 | 1.47 | 64.00 | 152.48 | 1344.25 | 1247.00 |
| C-0021 | 4 | 384 | 576 | 4096 | 1 | 31.88 | 16.50 | 4.25 | 32.12 | 2.70 | 87.45 | 3.66 | 0.93 | 64.00 | 184.70 | 1312.03 | 1214.78 |
| C-0022 | 4 | 384 | 576 | 4096 | 2 | 31.88 | 16.50 | 8.50 | 32.12 | 2.70 | 91.70 | 3.49 | 0.89 | 64.00 | 188.95 | 1307.78 | 1210.53 |
| C-0023 | 4 | 384 | 576 | 8192 | 1 | 31.88 | 33.00 | 4.25 | 64.25 | 2.70 | 136.08 | 2.35 | 0.60 | 64.00 | 233.33 | 1263.41 | 1166.16 |
| C-0024 | 4 | 384 | 576 | 8192 | 2 | 31.88 | 33.00 | 8.50 | 64.25 | 2.70 | 140.33 | 2.28 | 0.58 | 64.00 | 237.58 | 1259.16 | 1161.91 |
| C-0025 | 4 | 512 | 768 | 1024 | 1 | 42.50 | 4.12 | 4.25 | 8.03 | 2.70 | 61.61 | 5.19 | 1.32 | 64.00 | 158.86 | 1337.88 | 1240.63 |
| C-0026 | 4 | 512 | 768 | 1024 | 2 | 42.50 | 4.12 | 8.50 | 8.03 | 2.70 | 65.86 | 4.86 | 1.23 | 64.00 | 163.11 | 1333.63 | 1236.38 |
| C-0027 | 4 | 512 | 768 | 4096 | 1 | 42.50 | 16.50 | 4.25 | 32.12 | 2.70 | 98.08 | 3.26 | 0.83 | 64.00 | 195.33 | 1301.41 | 1204.16 |
| C-0028 | 4 | 512 | 768 | 4096 | 2 | 42.50 | 16.50 | 8.50 | 32.12 | 2.70 | 102.33 | 3.13 | 0.79 | 64.00 | 199.58 | 1297.16 | 1199.91 |
| C-0029 | 4 | 512 | 768 | 8192 | 1 | 42.50 | 33.00 | 4.25 | 64.25 | 2.70 | 146.70 | 2.18 | 0.55 | 64.00 | 243.95 | 1252.78 | 1155.53 |
| C-0030 | 4 | 512 | 768 | 8192 | 2 | 42.50 | 33.00 | 8.50 | 64.25 | 2.70 | 150.95 | 2.12 | 0.54 | 64.00 | 248.20 | 1248.53 | 1151.28 |
| C-0031 | 8 | 64 | 96 | 1024 | 1 | 5.62 | 3.09 | 4.25 | 16.06 | 2.70 | 31.73 | 10.08 | 2.56 | 128.00 | 144.98 | 1367.75 | 1254.50 |
| C-0032 | 8 | 64 | 96 | 1024 | 2 | 5.62 | 3.09 | 8.50 | 16.06 | 2.70 | 35.98 | 8.89 | 2.26 | 128.00 | 149.23 | 1363.50 | 1250.25 |
| C-0033 | 8 | 64 | 96 | 4096 | 1 | 5.62 | 12.38 | 4.25 | 64.25 | 2.70 | 89.20 | 3.59 | 0.91 | 128.00 | 202.45 | 1310.28 | 1197.03 |
| C-0034 | 8 | 64 | 96 | 4096 | 2 | 5.62 | 12.38 | 8.50 | 64.25 | 2.70 | 93.45 | 3.42 | 0.87 | 128.00 | 206.70 | 1306.03 | 1192.78 |
| C-0035 | 8 | 64 | 96 | 8192 | 1 | 5.62 | 24.75 | 4.25 | 128.50 | 2.70 | 165.83 | 1.93 | 0.49 | 128.00 | 279.08 | 1233.66 | 1120.41 |
| C-0036 | 8 | 64 | 96 | 8192 | 2 | 5.62 | 24.75 | 8.50 | 128.50 | 2.70 | 170.08 | 1.88 | 0.48 | 128.00 | 283.33 | 1229.41 | 1116.16 |
| C-0037 | 8 | 128 | 192 | 1024 | 1 | 11.25 | 3.09 | 4.25 | 16.06 | 2.70 | 37.36 | 8.57 | 2.17 | 128.00 | 150.61 | 1362.13 | 1248.88 |
| C-0038 | 8 | 128 | 192 | 1024 | 2 | 11.25 | 3.09 | 8.50 | 16.06 | 2.70 | 41.61 | 7.69 | 1.95 | 128.00 | 154.86 | 1357.88 | 1244.63 |
| C-0039 | 8 | 128 | 192 | 4096 | 1 | 11.25 | 12.38 | 4.25 | 64.25 | 2.70 | 94.83 | 3.37 | 0.86 | 128.00 | 208.08 | 1304.66 | 1191.41 |
| C-0040 | 8 | 128 | 192 | 4096 | 2 | 11.25 | 12.38 | 8.50 | 64.25 | 2.70 | 99.08 | 3.23 | 0.82 | 128.00 | 212.33 | 1300.41 | 1187.16 |
| C-0041 | 8 | 128 | 192 | 8192 | 1 | 11.25 | 24.75 | 4.25 | 128.50 | 2.70 | 171.45 | 1.87 | 0.47 | 128.00 | 284.70 | 1228.03 | 1114.78 |
| C-0042 | 8 | 128 | 192 | 8192 | 2 | 11.25 | 24.75 | 8.50 | 128.50 | 2.70 | 175.70 | 1.82 | 0.46 | 128.00 | 288.95 | 1223.78 | 1110.53 |
| C-0043 | 8 | 256 | 384 | 1024 | 1 | 22.50 | 3.09 | 4.25 | 16.06 | 2.70 | 48.61 | 6.58 | 1.67 | 128.00 | 161.86 | 1350.88 | 1237.63 |
| C-0044 | 8 | 256 | 384 | 1024 | 2 | 22.50 | 3.09 | 8.50 | 16.06 | 2.70 | 52.86 | 6.05 | 1.54 | 128.00 | 166.11 | 1346.63 | 1233.38 |
| C-0045 | 8 | 256 | 384 | 4096 | 1 | 22.50 | 12.38 | 4.25 | 64.25 | 2.70 | 106.08 | 3.02 | 0.77 | 128.00 | 219.33 | 1293.41 | 1180.16 |
| C-0046 | 8 | 256 | 384 | 4096 | 2 | 22.50 | 12.38 | 8.50 | 64.25 | 2.70 | 110.33 | 2.90 | 0.74 | 128.00 | 223.58 | 1289.16 | 1175.91 |
| C-0047 | 8 | 256 | 384 | 8192 | 1 | 22.50 | 24.75 | 4.25 | 128.50 | 2.70 | 182.70 | 1.75 | 0.44 | 128.00 | 295.95 | 1216.78 | 1103.53 |
| C-0048 | 8 | 256 | 384 | 8192 | 2 | 22.50 | 24.75 | 8.50 | 128.50 | 2.70 | 186.95 | 1.71 | 0.43 | 128.00 | 300.20 | 1212.53 | 1099.28 |
| C-0049 | 8 | 384 | 576 | 1024 | 1 | 33.75 | 3.09 | 4.25 | 16.06 | 2.70 | 59.86 | 5.35 | 1.36 | 128.00 | 173.11 | 1339.63 | 1226.38 |
| C-0050 | 8 | 384 | 576 | 1024 | 2 | 33.75 | 3.09 | 8.50 | 16.06 | 2.70 | 64.11 | 4.99 | 1.27 | 128.00 | 177.36 | 1335.38 | 1222.13 |
| C-0051 | 8 | 384 | 576 | 4096 | 1 | 33.75 | 12.38 | 4.25 | 64.25 | 2.70 | 117.33 | 2.73 | 0.69 | 128.00 | 230.58 | 1282.16 | 1168.91 |
| C-0052 | 8 | 384 | 576 | 4096 | 2 | 33.75 | 12.38 | 8.50 | 64.25 | 2.70 | 121.58 | 2.63 | 0.67 | 128.00 | 234.83 | 1277.91 | 1164.66 |
| C-0053 | 8 | 384 | 576 | 8192 | 1 | 33.75 | 24.75 | 4.25 | 128.50 | 2.70 | 193.95 | 1.65 | 0.42 | 128.00 | 307.20 | 1205.53 | 1092.28 |
| C-0054 | 8 | 384 | 576 | 8192 | 2 | 33.75 | 24.75 | 8.50 | 128.50 | 2.70 | 198.20 | 1.61 | 0.41 | 128.00 | 311.45 | 1201.28 | 1088.03 |
| C-0055 | 8 | 512 | 768 | 1024 | 1 | 45.00 | 3.09 | 4.25 | 16.06 | 2.70 | 71.11 | 4.50 | 1.14 | 128.00 | 184.36 | 1328.38 | 1215.13 |
| C-0056 | 8 | 512 | 768 | 1024 | 2 | 45.00 | 3.09 | 8.50 | 16.06 | 2.70 | 75.36 | 4.25 | 1.08 | 128.00 | 188.61 | 1324.13 | 1210.88 |
| C-0057 | 8 | 512 | 768 | 4096 | 1 | 45.00 | 12.38 | 4.25 | 64.25 | 2.70 | 128.58 | 2.49 | 0.63 | 128.00 | 241.83 | 1270.91 | 1157.66 |
| C-0058 | 8 | 512 | 768 | 4096 | 2 | 45.00 | 12.38 | 8.50 | 64.25 | 2.70 | 132.83 | 2.41 | 0.61 | 128.00 | 246.08 | 1266.66 | 1153.41 |
| C-0059 | 8 | 512 | 768 | 8192 | 1 | 45.00 | 24.75 | 4.25 | 128.50 | 2.70 | 205.20 | 1.56 | 0.40 | 128.00 | 318.45 | 1194.28 | 1081.03 |
| C-0060 | 8 | 512 | 768 | 8192 | 2 | 45.00 | 24.75 | 8.50 | 128.50 | 2.70 | 209.45 | 1.53 | 0.39 | 128.00 | 322.70 | 1190.03 | 1076.78 |
| C-0061 | 12 | 64 | 96 | 1024 | 1 | 5.94 | 2.06 | 4.25 | 24.09 | 2.70 | 39.05 | 8.20 | 2.08 | 192.00 | 168.30 | 1360.44 | 1231.19 |
| C-0062 | 12 | 64 | 96 | 1024 | 2 | 5.94 | 2.06 | 8.50 | 24.09 | 2.70 | 43.30 | 7.39 | 1.88 | 192.00 | 172.55 | 1356.19 | 1226.94 |
| C-0063 | 12 | 64 | 96 | 4096 | 1 | 5.94 | 8.25 | 4.25 | 96.38 | 2.70 | 117.52 | 2.72 | 0.69 | 192.00 | 246.77 | 1281.97 | 1152.72 |
| C-0064 | 12 | 64 | 96 | 4096 | 2 | 5.94 | 8.25 | 8.50 | 96.38 | 2.70 | 121.77 | 2.63 | 0.67 | 192.00 | 251.02 | 1277.72 | 1148.47 |
| C-0065 | 12 | 64 | 96 | 8192 | 1 | 5.94 | 16.50 | 4.25 | 192.75 | 2.70 | 222.14 | 1.44 | 0.37 | 192.00 | 351.39 | 1177.34 | 1048.09 |
| C-0066 | 12 | 64 | 96 | 8192 | 2 | 5.94 | 16.50 | 8.50 | 192.75 | 2.70 | 226.39 | 1.41 | 0.36 | 192.00 | 355.64 | 1173.09 | 1043.84 |
| C-0067 | 12 | 128 | 192 | 1024 | 1 | 11.88 | 2.06 | 4.25 | 24.09 | 2.70 | 44.98 | 7.11 | 1.81 | 192.00 | 174.23 | 1354.50 | 1225.25 |
| C-0068 | 12 | 128 | 192 | 1024 | 2 | 11.88 | 2.06 | 8.50 | 24.09 | 2.70 | 49.23 | 6.50 | 1.65 | 192.00 | 178.48 | 1350.25 | 1221.00 |
| C-0069 | 12 | 128 | 192 | 4096 | 1 | 11.88 | 8.25 | 4.25 | 96.38 | 2.70 | 123.45 | 2.59 | 0.66 | 192.00 | 252.70 | 1276.03 | 1146.78 |
| C-0070 | 12 | 128 | 192 | 4096 | 2 | 11.88 | 8.25 | 8.50 | 96.38 | 2.70 | 127.70 | 2.51 | 0.64 | 192.00 | 256.95 | 1271.78 | 1142.53 |
| C-0071 | 12 | 128 | 192 | 8192 | 1 | 11.88 | 16.50 | 4.25 | 192.75 | 2.70 | 228.08 | 1.40 | 0.36 | 192.00 | 357.33 | 1171.41 | 1042.16 |
| C-0072 | 12 | 128 | 192 | 8192 | 2 | 11.88 | 16.50 | 8.50 | 192.75 | 2.70 | 232.33 | 1.38 | 0.35 | 192.00 | 361.58 | 1167.16 | 1037.91 |
| C-0073 | 12 | 256 | 384 | 1024 | 1 | 23.75 | 2.06 | 4.25 | 24.09 | 2.70 | 56.86 | 5.63 | 1.43 | 192.00 | 186.11 | 1342.63 | 1213.38 |
| C-0074 | 12 | 256 | 384 | 1024 | 2 | 23.75 | 2.06 | 8.50 | 24.09 | 2.70 | 61.11 | 5.24 | 1.33 | 192.00 | 190.36 | 1338.38 | 1209.13 |
| C-0075 | 12 | 256 | 384 | 4096 | 1 | 23.75 | 8.25 | 4.25 | 96.38 | 2.70 | 135.33 | 2.36 | 0.60 | 192.00 | 264.58 | 1264.16 | 1134.91 |
| C-0076 | 12 | 256 | 384 | 4096 | 2 | 23.75 | 8.25 | 8.50 | 96.38 | 2.70 | 139.58 | 2.29 | 0.58 | 192.00 | 268.83 | 1259.91 | 1130.66 |
| C-0077 | 12 | 256 | 384 | 8192 | 1 | 23.75 | 16.50 | 4.25 | 192.75 | 2.70 | 239.95 | 1.33 | 0.34 | 192.00 | 369.20 | 1159.53 | 1030.28 |
| C-0078 | 12 | 256 | 384 | 8192 | 2 | 23.75 | 16.50 | 8.50 | 192.75 | 2.70 | 244.20 | 1.31 | 0.33 | 192.00 | 373.45 | 1155.28 | 1026.03 |
| C-0079 | 12 | 384 | 576 | 1024 | 1 | 35.62 | 2.06 | 4.25 | 24.09 | 2.70 | 68.73 | 4.66 | 1.18 | 192.00 | 197.98 | 1330.75 | 1201.50 |
| C-0080 | 12 | 384 | 576 | 1024 | 2 | 35.62 | 2.06 | 8.50 | 24.09 | 2.70 | 72.98 | 4.38 | 1.11 | 192.00 | 202.23 | 1326.50 | 1197.25 |
| C-0081 | 12 | 384 | 576 | 4096 | 1 | 35.62 | 8.25 | 4.25 | 96.38 | 2.70 | 147.20 | 2.17 | 0.55 | 192.00 | 276.45 | 1252.28 | 1123.03 |
| C-0082 | 12 | 384 | 576 | 4096 | 2 | 35.62 | 8.25 | 8.50 | 96.38 | 2.70 | 151.45 | 2.11 | 0.54 | 192.00 | 280.70 | 1248.03 | 1118.78 |
| C-0083 | 12 | 384 | 576 | 8192 | 1 | 35.62 | 16.50 | 4.25 | 192.75 | 2.70 | 251.83 | 1.27 | 0.32 | 192.00 | 381.08 | 1147.66 | 1018.41 |
| C-0084 | 12 | 384 | 576 | 8192 | 2 | 35.62 | 16.50 | 8.50 | 192.75 | 2.70 | 256.08 | 1.25 | 0.32 | 192.00 | 385.33 | 1143.41 | 1014.16 |
| C-0085 | 12 | 512 | 768 | 1024 | 1 | 47.50 | 2.06 | 4.25 | 24.09 | 2.70 | 80.61 | 3.97 | 1.01 | 192.00 | 209.86 | 1318.88 | 1189.63 |
| C-0086 | 12 | 512 | 768 | 1024 | 2 | 47.50 | 2.06 | 8.50 | 24.09 | 2.70 | 84.86 | 3.77 | 0.96 | 192.00 | 214.11 | 1314.63 | 1185.38 |
| C-0087 | 12 | 512 | 768 | 4096 | 1 | 47.50 | 8.25 | 4.25 | 96.38 | 2.70 | 159.08 | 2.01 | 0.51 | 192.00 | 288.33 | 1240.41 | 1111.16 |
| C-0088 | 12 | 512 | 768 | 4096 | 2 | 47.50 | 8.25 | 8.50 | 96.38 | 2.70 | 163.33 | 1.96 | 0.50 | 192.00 | 292.58 | 1236.16 | 1106.91 |
| C-0089 | 12 | 512 | 768 | 8192 | 1 | 47.50 | 16.50 | 4.25 | 192.75 | 2.70 | 263.70 | 1.21 | 0.31 | 192.00 | 392.95 | 1135.78 | 1006.53 |
| C-0090 | 12 | 512 | 768 | 8192 | 2 | 47.50 | 16.50 | 8.50 | 192.75 | 2.70 | 267.95 | 1.19 | 0.30 | 192.00 | 397.20 | 1131.53 | 1002.28 |
| C-0091 | 16 | 64 | 96 | 1024 | 1 | 6.25 | 1.03 | 4.25 | 32.12 | 2.70 | 46.36 | 6.90 | 1.75 | 256.00 | 191.61 | 1353.13 | 1207.88 |
| C-0092 | 16 | 64 | 96 | 1024 | 2 | 6.25 | 1.03 | 8.50 | 32.12 | 2.70 | 50.61 | 6.32 | 1.61 | 256.00 | 195.86 | 1348.88 | 1203.63 |
| C-0093 | 16 | 64 | 96 | 4096 | 1 | 6.25 | 4.12 | 4.25 | 128.50 | 2.70 | 145.83 | 2.19 | 0.56 | 256.00 | 291.08 | 1253.66 | 1108.41 |
| C-0094 | 16 | 64 | 96 | 4096 | 2 | 6.25 | 4.12 | 8.50 | 128.50 | 2.70 | 150.08 | 2.13 | 0.54 | 256.00 | 295.33 | 1249.41 | 1104.16 |
| C-0095 | 16 | 64 | 96 | 8192 | 1 | 6.25 | 8.25 | 4.25 | 257.00 | 2.70 | 278.45 | 1.15 | 0.29 | 256.00 | 423.70 | 1121.03 | 975.78 |
| C-0096 | 16 | 64 | 96 | 8192 | 2 | 6.25 | 8.25 | 8.50 | 257.00 | 2.70 | 282.70 | 1.13 | 0.29 | 256.00 | 427.95 | 1116.78 | 971.53 |
| C-0097 | 16 | 128 | 192 | 1024 | 1 | 12.50 | 1.03 | 4.25 | 32.12 | 2.70 | 52.61 | 6.08 | 1.54 | 256.00 | 197.86 | 1346.88 | 1201.63 |
| C-0098 | 16 | 128 | 192 | 1024 | 2 | 12.50 | 1.03 | 8.50 | 32.12 | 2.70 | 56.86 | 5.63 | 1.43 | 256.00 | 202.11 | 1342.63 | 1197.38 |
| C-0099 | 16 | 128 | 192 | 4096 | 1 | 12.50 | 4.12 | 4.25 | 128.50 | 2.70 | 152.08 | 2.10 | 0.53 | 256.00 | 297.33 | 1247.41 | 1102.16 |
| C-0100 | 16 | 128 | 192 | 4096 | 2 | 12.50 | 4.12 | 8.50 | 128.50 | 2.70 | 156.33 | 2.05 | 0.52 | 256.00 | 301.58 | 1243.16 | 1097.91 |
| C-0101 | 16 | 128 | 192 | 8192 | 1 | 12.50 | 8.25 | 4.25 | 257.00 | 2.70 | 284.70 | 1.12 | 0.29 | 256.00 | 429.95 | 1114.78 | 969.53 |
| C-0102 | 16 | 128 | 192 | 8192 | 2 | 12.50 | 8.25 | 8.50 | 257.00 | 2.70 | 288.95 | 1.11 | 0.28 | 256.00 | 434.20 | 1110.53 | 965.28 |
| C-0103 | 16 | 256 | 384 | 1024 | 1 | 25.00 | 1.03 | 4.25 | 32.12 | 2.70 | 65.11 | 4.91 | 1.25 | 256.00 | 210.36 | 1334.38 | 1189.13 |
| C-0104 | 16 | 256 | 384 | 1024 | 2 | 25.00 | 1.03 | 8.50 | 32.12 | 2.70 | 69.36 | 4.61 | 1.17 | 256.00 | 214.61 | 1330.13 | 1184.88 |
| C-0105 | 16 | 256 | 384 | 4096 | 1 | 25.00 | 4.12 | 4.25 | 128.50 | 2.70 | 164.58 | 1.94 | 0.49 | 256.00 | 309.83 | 1234.91 | 1089.66 |
| C-0106 | 16 | 256 | 384 | 4096 | 2 | 25.00 | 4.12 | 8.50 | 128.50 | 2.70 | 168.83 | 1.90 | 0.48 | 256.00 | 314.08 | 1230.66 | 1085.41 |
| C-0107 | 16 | 256 | 384 | 8192 | 1 | 25.00 | 8.25 | 4.25 | 257.00 | 2.70 | 297.20 | 1.08 | 0.27 | 256.00 | 442.45 | 1102.28 | 957.03 |
| C-0108 | 16 | 256 | 384 | 8192 | 2 | 25.00 | 8.25 | 8.50 | 257.00 | 2.70 | 301.45 | 1.06 | 0.27 | 256.00 | 446.70 | 1098.03 | 952.78 |
| C-0109 | 16 | 384 | 576 | 1024 | 1 | 37.50 | 1.03 | 4.25 | 32.12 | 2.70 | 77.61 | 4.12 | 1.05 | 256.00 | 222.86 | 1321.88 | 1176.63 |
| C-0110 | 16 | 384 | 576 | 1024 | 2 | 37.50 | 1.03 | 8.50 | 32.12 | 2.70 | 81.86 | 3.91 | 0.99 | 256.00 | 227.11 | 1317.63 | 1172.38 |
| C-0111 | 16 | 384 | 576 | 4096 | 1 | 37.50 | 4.12 | 4.25 | 128.50 | 2.70 | 177.08 | 1.81 | 0.46 | 256.00 | 322.33 | 1222.41 | 1077.16 |
| C-0112 | 16 | 384 | 576 | 4096 | 2 | 37.50 | 4.12 | 8.50 | 128.50 | 2.70 | 181.33 | 1.76 | 0.45 | 256.00 | 326.58 | 1218.16 | 1072.91 |
| C-0113 | 16 | 384 | 576 | 8192 | 1 | 37.50 | 8.25 | 4.25 | 257.00 | 2.70 | 309.70 | 1.03 | 0.26 | 256.00 | 454.95 | 1089.78 | 944.53 |
| C-0114 | 16 | 384 | 576 | 8192 | 2 | 37.50 | 8.25 | 8.50 | 257.00 | 2.70 | 313.95 | 1.02 | 0.26 | 256.00 | 459.20 | 1085.53 | 940.28 |
| C-0115 | 16 | 512 | 768 | 1024 | 1 | 50.00 | 1.03 | 4.25 | 32.12 | 2.70 | 90.11 | 3.55 | 0.90 | 256.00 | 235.36 | 1309.38 | 1164.13 |
| C-0116 | 16 | 512 | 768 | 1024 | 2 | 50.00 | 1.03 | 8.50 | 32.12 | 2.70 | 94.36 | 3.39 | 0.86 | 256.00 | 239.61 | 1305.13 | 1159.88 |
| C-0117 | 16 | 512 | 768 | 4096 | 1 | 50.00 | 4.12 | 4.25 | 128.50 | 2.70 | 189.58 | 1.69 | 0.43 | 256.00 | 334.83 | 1209.91 | 1064.66 |
| C-0118 | 16 | 512 | 768 | 4096 | 2 | 50.00 | 4.12 | 8.50 | 128.50 | 2.70 | 193.83 | 1.65 | 0.42 | 256.00 | 339.08 | 1205.66 | 1060.41 |
| C-0119 | 16 | 512 | 768 | 8192 | 1 | 50.00 | 8.25 | 4.25 | 257.00 | 2.70 | 322.20 | 0.99 | 0.25 | 256.00 | 467.45 | 1077.28 | 932.03 |
| C-0120 | 16 | 512 | 768 | 8192 | 2 | 50.00 | 8.25 | 8.50 | 257.00 | 2.70 | 326.45 | 0.98 | 0.25 | 256.00 | 471.70 | 1073.03 | 927.78 |

### C.2　封存历史 N=32,768 token
| 场景 | M | rK | rV | κ | anchor | factor MiB | EB MiB | anchor MiB | active×2 MiB | tail+sel MiB | post MiB | FP16比 | SAW比 | host raw MiB | seal情景 MiB | 余量post MiB | 余量seal MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-0121 | 4 | 64 | 96 | 1024 | 1 | 10.31 | 4.12 | 8.50 | 8.03 | 2.83 | 33.80 | 18.94 | 4.81 | 128.00 | 212.30 | 1365.69 | 1187.19 |
| C-0122 | 4 | 64 | 96 | 1024 | 2 | 10.31 | 4.12 | 17.00 | 8.03 | 2.83 | 42.30 | 15.13 | 3.84 | 128.00 | 220.80 | 1357.19 | 1178.69 |
| C-0123 | 4 | 64 | 96 | 4096 | 1 | 10.31 | 16.50 | 8.50 | 32.12 | 2.83 | 70.27 | 9.11 | 2.31 | 128.00 | 248.77 | 1329.22 | 1150.72 |
| C-0124 | 4 | 64 | 96 | 4096 | 2 | 10.31 | 16.50 | 17.00 | 32.12 | 2.83 | 78.77 | 8.13 | 2.06 | 128.00 | 257.27 | 1320.72 | 1142.22 |
| C-0125 | 4 | 64 | 96 | 8192 | 1 | 10.31 | 33.00 | 8.50 | 64.25 | 2.83 | 118.89 | 5.38 | 1.37 | 128.00 | 297.39 | 1280.59 | 1102.09 |
| C-0126 | 4 | 64 | 96 | 8192 | 2 | 10.31 | 33.00 | 17.00 | 64.25 | 2.83 | 127.39 | 5.02 | 1.28 | 128.00 | 305.89 | 1272.09 | 1093.59 |
| C-0127 | 4 | 128 | 192 | 1024 | 1 | 20.62 | 4.12 | 8.50 | 8.03 | 2.83 | 44.11 | 14.51 | 3.68 | 128.00 | 222.61 | 1355.38 | 1176.88 |
| C-0128 | 4 | 128 | 192 | 1024 | 2 | 20.62 | 4.12 | 17.00 | 8.03 | 2.83 | 52.61 | 12.17 | 3.09 | 128.00 | 231.11 | 1346.88 | 1168.38 |
| C-0129 | 4 | 128 | 192 | 4096 | 1 | 20.62 | 16.50 | 8.50 | 32.12 | 2.83 | 80.58 | 7.94 | 2.02 | 128.00 | 259.08 | 1318.91 | 1140.41 |
| C-0130 | 4 | 128 | 192 | 4096 | 2 | 20.62 | 16.50 | 17.00 | 32.12 | 2.83 | 89.08 | 7.18 | 1.82 | 128.00 | 267.58 | 1310.41 | 1131.91 |
| C-0131 | 4 | 128 | 192 | 8192 | 1 | 20.62 | 33.00 | 8.50 | 64.25 | 2.83 | 129.20 | 4.95 | 1.26 | 128.00 | 307.70 | 1270.28 | 1091.78 |
| C-0132 | 4 | 128 | 192 | 8192 | 2 | 20.62 | 33.00 | 17.00 | 64.25 | 2.83 | 137.70 | 4.65 | 1.18 | 128.00 | 316.20 | 1261.78 | 1083.28 |
| C-0133 | 4 | 256 | 384 | 1024 | 1 | 41.25 | 4.12 | 8.50 | 8.03 | 2.83 | 64.73 | 9.89 | 2.51 | 128.00 | 243.23 | 1334.75 | 1156.25 |
| C-0134 | 4 | 256 | 384 | 1024 | 2 | 41.25 | 4.12 | 17.00 | 8.03 | 2.83 | 73.23 | 8.74 | 2.22 | 128.00 | 251.73 | 1326.25 | 1147.75 |
| C-0135 | 4 | 256 | 384 | 4096 | 1 | 41.25 | 16.50 | 8.50 | 32.12 | 2.83 | 101.20 | 6.32 | 1.61 | 128.00 | 279.70 | 1298.28 | 1119.78 |
| C-0136 | 4 | 256 | 384 | 4096 | 2 | 41.25 | 16.50 | 17.00 | 32.12 | 2.83 | 109.70 | 5.83 | 1.48 | 128.00 | 288.20 | 1289.78 | 1111.28 |
| C-0137 | 4 | 256 | 384 | 8192 | 1 | 41.25 | 33.00 | 8.50 | 64.25 | 2.83 | 149.83 | 4.27 | 1.08 | 128.00 | 328.33 | 1249.66 | 1071.16 |
| C-0138 | 4 | 256 | 384 | 8192 | 2 | 41.25 | 33.00 | 17.00 | 64.25 | 2.83 | 158.33 | 4.04 | 1.03 | 128.00 | 336.83 | 1241.16 | 1062.66 |
| C-0139 | 4 | 384 | 576 | 1024 | 1 | 61.88 | 4.12 | 8.50 | 8.03 | 2.83 | 85.36 | 7.50 | 1.90 | 128.00 | 263.86 | 1314.13 | 1135.63 |
| C-0140 | 4 | 384 | 576 | 1024 | 2 | 61.88 | 4.12 | 17.00 | 8.03 | 2.83 | 93.86 | 6.82 | 1.73 | 128.00 | 272.36 | 1305.63 | 1127.13 |
| C-0141 | 4 | 384 | 576 | 4096 | 1 | 61.88 | 16.50 | 8.50 | 32.12 | 2.83 | 121.83 | 5.25 | 1.33 | 128.00 | 300.33 | 1277.66 | 1099.16 |
| C-0142 | 4 | 384 | 576 | 4096 | 2 | 61.88 | 16.50 | 17.00 | 32.12 | 2.83 | 130.33 | 4.91 | 1.25 | 128.00 | 308.83 | 1269.16 | 1090.66 |
| C-0143 | 4 | 384 | 576 | 8192 | 1 | 61.88 | 33.00 | 8.50 | 64.25 | 2.83 | 170.45 | 3.75 | 0.95 | 128.00 | 348.95 | 1229.03 | 1050.53 |
| C-0144 | 4 | 384 | 576 | 8192 | 2 | 61.88 | 33.00 | 17.00 | 64.25 | 2.83 | 178.95 | 3.58 | 0.91 | 128.00 | 357.45 | 1220.53 | 1042.03 |
| C-0145 | 4 | 512 | 768 | 1024 | 1 | 82.50 | 4.12 | 8.50 | 8.03 | 2.83 | 105.98 | 6.04 | 1.53 | 128.00 | 284.48 | 1293.50 | 1115.00 |
| C-0146 | 4 | 512 | 768 | 1024 | 2 | 82.50 | 4.12 | 17.00 | 8.03 | 2.83 | 114.48 | 5.59 | 1.42 | 128.00 | 292.98 | 1285.00 | 1106.50 |
| C-0147 | 4 | 512 | 768 | 4096 | 1 | 82.50 | 16.50 | 8.50 | 32.12 | 2.83 | 142.45 | 4.49 | 1.14 | 128.00 | 320.95 | 1257.03 | 1078.53 |
| C-0148 | 4 | 512 | 768 | 4096 | 2 | 82.50 | 16.50 | 17.00 | 32.12 | 2.83 | 150.95 | 4.24 | 1.08 | 128.00 | 329.45 | 1248.53 | 1070.03 |
| C-0149 | 4 | 512 | 768 | 8192 | 1 | 82.50 | 33.00 | 8.50 | 64.25 | 2.83 | 191.08 | 3.35 | 0.85 | 128.00 | 369.58 | 1208.41 | 1029.91 |
| C-0150 | 4 | 512 | 768 | 8192 | 2 | 82.50 | 33.00 | 17.00 | 64.25 | 2.83 | 199.58 | 3.21 | 0.81 | 128.00 | 378.08 | 1199.91 | 1021.41 |
| C-0151 | 8 | 64 | 96 | 1024 | 1 | 10.62 | 3.09 | 8.50 | 16.06 | 2.83 | 41.11 | 15.57 | 3.95 | 256.00 | 235.61 | 1358.38 | 1163.88 |
| C-0152 | 8 | 64 | 96 | 1024 | 2 | 10.62 | 3.09 | 17.00 | 16.06 | 2.83 | 49.61 | 12.90 | 3.28 | 256.00 | 244.11 | 1349.88 | 1155.38 |
| C-0153 | 8 | 64 | 96 | 4096 | 1 | 10.62 | 12.38 | 8.50 | 64.25 | 2.83 | 98.58 | 6.49 | 1.65 | 256.00 | 293.08 | 1300.91 | 1106.41 |
| C-0154 | 8 | 64 | 96 | 4096 | 2 | 10.62 | 12.38 | 17.00 | 64.25 | 2.83 | 107.08 | 5.98 | 1.52 | 256.00 | 301.58 | 1292.41 | 1097.91 |
| C-0155 | 8 | 64 | 96 | 8192 | 1 | 10.62 | 24.75 | 8.50 | 128.50 | 2.83 | 175.20 | 3.65 | 0.93 | 256.00 | 369.70 | 1224.28 | 1029.78 |
| C-0156 | 8 | 64 | 96 | 8192 | 2 | 10.62 | 24.75 | 17.00 | 128.50 | 2.83 | 183.70 | 3.48 | 0.88 | 256.00 | 378.20 | 1215.78 | 1021.28 |
| C-0157 | 8 | 128 | 192 | 1024 | 1 | 21.25 | 3.09 | 8.50 | 16.06 | 2.83 | 51.73 | 12.37 | 3.14 | 256.00 | 246.23 | 1347.75 | 1153.25 |
| C-0158 | 8 | 128 | 192 | 1024 | 2 | 21.25 | 3.09 | 17.00 | 16.06 | 2.83 | 60.23 | 10.63 | 2.70 | 256.00 | 254.73 | 1339.25 | 1144.75 |
| C-0159 | 8 | 128 | 192 | 4096 | 1 | 21.25 | 12.38 | 8.50 | 64.25 | 2.83 | 109.20 | 5.86 | 1.49 | 256.00 | 303.70 | 1290.28 | 1095.78 |
| C-0160 | 8 | 128 | 192 | 4096 | 2 | 21.25 | 12.38 | 17.00 | 64.25 | 2.83 | 117.70 | 5.44 | 1.38 | 256.00 | 312.20 | 1281.78 | 1087.28 |
| C-0161 | 8 | 128 | 192 | 8192 | 1 | 21.25 | 24.75 | 8.50 | 128.50 | 2.83 | 185.83 | 3.44 | 0.87 | 256.00 | 380.33 | 1213.66 | 1019.16 |
| C-0162 | 8 | 128 | 192 | 8192 | 2 | 21.25 | 24.75 | 17.00 | 128.50 | 2.83 | 194.33 | 3.29 | 0.84 | 256.00 | 388.83 | 1205.16 | 1010.66 |
| C-0163 | 8 | 256 | 384 | 1024 | 1 | 42.50 | 3.09 | 8.50 | 16.06 | 2.83 | 72.98 | 8.77 | 2.23 | 256.00 | 267.48 | 1326.50 | 1132.00 |
| C-0164 | 8 | 256 | 384 | 1024 | 2 | 42.50 | 3.09 | 17.00 | 16.06 | 2.83 | 81.48 | 7.85 | 1.99 | 256.00 | 275.98 | 1318.00 | 1123.50 |
| C-0165 | 8 | 256 | 384 | 4096 | 1 | 42.50 | 12.38 | 8.50 | 64.25 | 2.83 | 130.45 | 4.91 | 1.25 | 256.00 | 324.95 | 1269.03 | 1074.53 |
| C-0166 | 8 | 256 | 384 | 4096 | 2 | 42.50 | 12.38 | 17.00 | 64.25 | 2.83 | 138.95 | 4.61 | 1.17 | 256.00 | 333.45 | 1260.53 | 1066.03 |
| C-0167 | 8 | 256 | 384 | 8192 | 1 | 42.50 | 24.75 | 8.50 | 128.50 | 2.83 | 207.08 | 3.09 | 0.78 | 256.00 | 401.58 | 1192.41 | 997.91 |
| C-0168 | 8 | 256 | 384 | 8192 | 2 | 42.50 | 24.75 | 17.00 | 128.50 | 2.83 | 215.58 | 2.97 | 0.75 | 256.00 | 410.08 | 1183.91 | 989.41 |
| C-0169 | 8 | 384 | 576 | 1024 | 1 | 63.75 | 3.09 | 8.50 | 16.06 | 2.83 | 94.23 | 6.79 | 1.72 | 256.00 | 288.73 | 1305.25 | 1110.75 |
| C-0170 | 8 | 384 | 576 | 1024 | 2 | 63.75 | 3.09 | 17.00 | 16.06 | 2.83 | 102.73 | 6.23 | 1.58 | 256.00 | 297.23 | 1296.75 | 1102.25 |
| C-0171 | 8 | 384 | 576 | 4096 | 1 | 63.75 | 12.38 | 8.50 | 64.25 | 2.83 | 151.70 | 4.22 | 1.07 | 256.00 | 346.20 | 1247.78 | 1053.28 |
| C-0172 | 8 | 384 | 576 | 4096 | 2 | 63.75 | 12.38 | 17.00 | 64.25 | 2.83 | 160.20 | 3.99 | 1.01 | 256.00 | 354.70 | 1239.28 | 1044.78 |
| C-0173 | 8 | 384 | 576 | 8192 | 1 | 63.75 | 24.75 | 8.50 | 128.50 | 2.83 | 228.33 | 2.80 | 0.71 | 256.00 | 422.83 | 1171.16 | 976.66 |
| C-0174 | 8 | 384 | 576 | 8192 | 2 | 63.75 | 24.75 | 17.00 | 128.50 | 2.83 | 236.83 | 2.70 | 0.69 | 256.00 | 431.33 | 1162.66 | 968.16 |
| C-0175 | 8 | 512 | 768 | 1024 | 1 | 85.00 | 3.09 | 8.50 | 16.06 | 2.83 | 115.48 | 5.54 | 1.41 | 256.00 | 309.98 | 1284.00 | 1089.50 |
| C-0176 | 8 | 512 | 768 | 1024 | 2 | 85.00 | 3.09 | 17.00 | 16.06 | 2.83 | 123.98 | 5.16 | 1.31 | 256.00 | 318.48 | 1275.50 | 1081.00 |
| C-0177 | 8 | 512 | 768 | 4096 | 1 | 85.00 | 12.38 | 8.50 | 64.25 | 2.83 | 172.95 | 3.70 | 0.94 | 256.00 | 367.45 | 1226.53 | 1032.03 |
| C-0178 | 8 | 512 | 768 | 4096 | 2 | 85.00 | 12.38 | 17.00 | 64.25 | 2.83 | 181.45 | 3.53 | 0.90 | 256.00 | 375.95 | 1218.03 | 1023.53 |
| C-0179 | 8 | 512 | 768 | 8192 | 1 | 85.00 | 24.75 | 8.50 | 128.50 | 2.83 | 249.58 | 2.56 | 0.65 | 256.00 | 444.08 | 1149.91 | 955.41 |
| C-0180 | 8 | 512 | 768 | 8192 | 2 | 85.00 | 24.75 | 17.00 | 128.50 | 2.83 | 258.08 | 2.48 | 0.63 | 256.00 | 452.58 | 1141.41 | 946.91 |
| C-0181 | 12 | 64 | 96 | 1024 | 1 | 10.94 | 2.06 | 8.50 | 24.09 | 2.83 | 48.42 | 13.22 | 3.36 | 384.00 | 258.92 | 1351.06 | 1140.56 |
| C-0182 | 12 | 64 | 96 | 1024 | 2 | 10.94 | 2.06 | 17.00 | 24.09 | 2.83 | 56.92 | 11.24 | 2.85 | 384.00 | 267.42 | 1342.56 | 1132.06 |
| C-0183 | 12 | 64 | 96 | 4096 | 1 | 10.94 | 8.25 | 8.50 | 96.38 | 2.83 | 126.89 | 5.04 | 1.28 | 384.00 | 337.39 | 1272.59 | 1062.09 |
| C-0184 | 12 | 64 | 96 | 4096 | 2 | 10.94 | 8.25 | 17.00 | 96.38 | 2.83 | 135.39 | 4.73 | 1.20 | 384.00 | 345.89 | 1264.09 | 1053.59 |
| C-0185 | 12 | 64 | 96 | 8192 | 1 | 10.94 | 16.50 | 8.50 | 192.75 | 2.83 | 231.52 | 2.76 | 0.70 | 384.00 | 442.02 | 1167.97 | 957.47 |
| C-0186 | 12 | 64 | 96 | 8192 | 2 | 10.94 | 16.50 | 17.00 | 192.75 | 2.83 | 240.02 | 2.67 | 0.68 | 384.00 | 450.52 | 1159.47 | 948.97 |
| C-0187 | 12 | 128 | 192 | 1024 | 1 | 21.88 | 2.06 | 8.50 | 24.09 | 2.83 | 59.36 | 10.78 | 2.74 | 384.00 | 269.86 | 1340.13 | 1129.63 |
| C-0188 | 12 | 128 | 192 | 1024 | 2 | 21.88 | 2.06 | 17.00 | 24.09 | 2.83 | 67.86 | 9.43 | 2.39 | 384.00 | 278.36 | 1331.63 | 1121.13 |
| C-0189 | 12 | 128 | 192 | 4096 | 1 | 21.88 | 8.25 | 8.50 | 96.38 | 2.83 | 137.83 | 4.64 | 1.18 | 384.00 | 348.33 | 1261.66 | 1051.16 |
| C-0190 | 12 | 128 | 192 | 4096 | 2 | 21.88 | 8.25 | 17.00 | 96.38 | 2.83 | 146.33 | 4.37 | 1.11 | 384.00 | 356.83 | 1253.16 | 1042.66 |
| C-0191 | 12 | 128 | 192 | 8192 | 1 | 21.88 | 16.50 | 8.50 | 192.75 | 2.83 | 242.45 | 2.64 | 0.67 | 384.00 | 452.95 | 1157.03 | 946.53 |
| C-0192 | 12 | 128 | 192 | 8192 | 2 | 21.88 | 16.50 | 17.00 | 192.75 | 2.83 | 250.95 | 2.55 | 0.65 | 384.00 | 461.45 | 1148.53 | 938.03 |
| C-0193 | 12 | 256 | 384 | 1024 | 1 | 43.75 | 2.06 | 8.50 | 24.09 | 2.83 | 81.23 | 7.88 | 2.00 | 384.00 | 291.73 | 1318.25 | 1107.75 |
| C-0194 | 12 | 256 | 384 | 1024 | 2 | 43.75 | 2.06 | 17.00 | 24.09 | 2.83 | 89.73 | 7.13 | 1.81 | 384.00 | 300.23 | 1309.75 | 1099.25 |
| C-0195 | 12 | 256 | 384 | 4096 | 1 | 43.75 | 8.25 | 8.50 | 96.38 | 2.83 | 159.70 | 4.01 | 1.02 | 384.00 | 370.20 | 1239.78 | 1029.28 |
| C-0196 | 12 | 256 | 384 | 4096 | 2 | 43.75 | 8.25 | 17.00 | 96.38 | 2.83 | 168.20 | 3.80 | 0.97 | 384.00 | 378.70 | 1231.28 | 1020.78 |
| C-0197 | 12 | 256 | 384 | 8192 | 1 | 43.75 | 16.50 | 8.50 | 192.75 | 2.83 | 264.33 | 2.42 | 0.61 | 384.00 | 474.83 | 1135.16 | 924.66 |
| C-0198 | 12 | 256 | 384 | 8192 | 2 | 43.75 | 16.50 | 17.00 | 192.75 | 2.83 | 272.83 | 2.35 | 0.60 | 384.00 | 483.33 | 1126.66 | 916.16 |
| C-0199 | 12 | 384 | 576 | 1024 | 1 | 65.62 | 2.06 | 8.50 | 24.09 | 2.83 | 103.11 | 6.21 | 1.58 | 384.00 | 313.61 | 1296.38 | 1085.88 |
| C-0200 | 12 | 384 | 576 | 1024 | 2 | 65.62 | 2.06 | 17.00 | 24.09 | 2.83 | 111.61 | 5.73 | 1.46 | 384.00 | 322.11 | 1287.88 | 1077.38 |
| C-0201 | 12 | 384 | 576 | 4096 | 1 | 65.62 | 8.25 | 8.50 | 96.38 | 2.83 | 181.58 | 3.52 | 0.89 | 384.00 | 392.08 | 1217.91 | 1007.41 |
| C-0202 | 12 | 384 | 576 | 4096 | 2 | 65.62 | 8.25 | 17.00 | 96.38 | 2.83 | 190.08 | 3.37 | 0.85 | 384.00 | 400.58 | 1209.41 | 998.91 |
| C-0203 | 12 | 384 | 576 | 8192 | 1 | 65.62 | 16.50 | 8.50 | 192.75 | 2.83 | 286.20 | 2.24 | 0.57 | 384.00 | 496.70 | 1113.28 | 902.78 |
| C-0204 | 12 | 384 | 576 | 8192 | 2 | 65.62 | 16.50 | 17.00 | 192.75 | 2.83 | 294.70 | 2.17 | 0.55 | 384.00 | 505.20 | 1104.78 | 894.28 |
| C-0205 | 12 | 512 | 768 | 1024 | 1 | 87.50 | 2.06 | 8.50 | 24.09 | 2.83 | 124.98 | 5.12 | 1.30 | 384.00 | 335.48 | 1274.50 | 1064.00 |
| C-0206 | 12 | 512 | 768 | 1024 | 2 | 87.50 | 2.06 | 17.00 | 24.09 | 2.83 | 133.48 | 4.79 | 1.22 | 384.00 | 343.98 | 1266.00 | 1055.50 |
| C-0207 | 12 | 512 | 768 | 4096 | 1 | 87.50 | 8.25 | 8.50 | 96.38 | 2.83 | 203.45 | 3.15 | 0.80 | 384.00 | 413.95 | 1196.03 | 985.53 |
| C-0208 | 12 | 512 | 768 | 4096 | 2 | 87.50 | 8.25 | 17.00 | 96.38 | 2.83 | 211.95 | 3.02 | 0.77 | 384.00 | 422.45 | 1187.53 | 977.03 |
| C-0209 | 12 | 512 | 768 | 8192 | 1 | 87.50 | 16.50 | 8.50 | 192.75 | 2.83 | 308.08 | 2.08 | 0.53 | 384.00 | 518.58 | 1091.41 | 880.91 |
| C-0210 | 12 | 512 | 768 | 8192 | 2 | 87.50 | 16.50 | 17.00 | 192.75 | 2.83 | 316.58 | 2.02 | 0.51 | 384.00 | 527.08 | 1082.91 | 872.41 |
| C-0211 | 16 | 64 | 96 | 1024 | 1 | 11.25 | 1.03 | 8.50 | 32.12 | 2.83 | 55.73 | 11.48 | 2.92 | 512.00 | 282.23 | 1343.75 | 1117.25 |
| C-0212 | 16 | 64 | 96 | 1024 | 2 | 11.25 | 1.03 | 17.00 | 32.12 | 2.83 | 64.23 | 9.96 | 2.53 | 512.00 | 290.73 | 1335.25 | 1108.75 |
| C-0213 | 16 | 64 | 96 | 4096 | 1 | 11.25 | 4.12 | 8.50 | 128.50 | 2.83 | 155.20 | 4.12 | 1.05 | 512.00 | 381.70 | 1244.28 | 1017.78 |
| C-0214 | 16 | 64 | 96 | 4096 | 2 | 11.25 | 4.12 | 17.00 | 128.50 | 2.83 | 163.70 | 3.91 | 0.99 | 512.00 | 390.20 | 1235.78 | 1009.28 |
| C-0215 | 16 | 64 | 96 | 8192 | 1 | 11.25 | 8.25 | 8.50 | 257.00 | 2.83 | 287.83 | 2.22 | 0.56 | 512.00 | 514.33 | 1111.66 | 885.16 |
| C-0216 | 16 | 64 | 96 | 8192 | 2 | 11.25 | 8.25 | 17.00 | 257.00 | 2.83 | 296.33 | 2.16 | 0.55 | 512.00 | 522.83 | 1103.16 | 876.66 |
| C-0217 | 16 | 128 | 192 | 1024 | 1 | 22.50 | 1.03 | 8.50 | 32.12 | 2.83 | 66.98 | 9.55 | 2.43 | 512.00 | 293.48 | 1332.50 | 1106.00 |
| C-0218 | 16 | 128 | 192 | 1024 | 2 | 22.50 | 1.03 | 17.00 | 32.12 | 2.83 | 75.48 | 8.48 | 2.15 | 512.00 | 301.98 | 1324.00 | 1097.50 |
| C-0219 | 16 | 128 | 192 | 4096 | 1 | 22.50 | 4.12 | 8.50 | 128.50 | 2.83 | 166.45 | 3.84 | 0.98 | 512.00 | 392.95 | 1233.03 | 1006.53 |
| C-0220 | 16 | 128 | 192 | 4096 | 2 | 22.50 | 4.12 | 17.00 | 128.50 | 2.83 | 174.95 | 3.66 | 0.93 | 512.00 | 401.45 | 1224.53 | 998.03 |
| C-0221 | 16 | 128 | 192 | 8192 | 1 | 22.50 | 8.25 | 8.50 | 257.00 | 2.83 | 299.08 | 2.14 | 0.54 | 512.00 | 525.58 | 1100.41 | 873.91 |
| C-0222 | 16 | 128 | 192 | 8192 | 2 | 22.50 | 8.25 | 17.00 | 257.00 | 2.83 | 307.58 | 2.08 | 0.53 | 512.00 | 534.08 | 1091.91 | 865.41 |
| C-0223 | 16 | 256 | 384 | 1024 | 1 | 45.00 | 1.03 | 8.50 | 32.12 | 2.83 | 89.48 | 7.15 | 1.82 | 512.00 | 315.98 | 1310.00 | 1083.50 |
| C-0224 | 16 | 256 | 384 | 1024 | 2 | 45.00 | 1.03 | 17.00 | 32.12 | 2.83 | 97.98 | 6.53 | 1.66 | 512.00 | 324.48 | 1301.50 | 1075.00 |
| C-0225 | 16 | 256 | 384 | 4096 | 1 | 45.00 | 4.12 | 8.50 | 128.50 | 2.83 | 188.95 | 3.39 | 0.86 | 512.00 | 415.45 | 1210.53 | 984.03 |
| C-0226 | 16 | 256 | 384 | 4096 | 2 | 45.00 | 4.12 | 17.00 | 128.50 | 2.83 | 197.45 | 3.24 | 0.82 | 512.00 | 423.95 | 1202.03 | 975.53 |
| C-0227 | 16 | 256 | 384 | 8192 | 1 | 45.00 | 8.25 | 8.50 | 257.00 | 2.83 | 321.58 | 1.99 | 0.51 | 512.00 | 548.08 | 1077.91 | 851.41 |
| C-0228 | 16 | 256 | 384 | 8192 | 2 | 45.00 | 8.25 | 17.00 | 257.00 | 2.83 | 330.08 | 1.94 | 0.49 | 512.00 | 556.58 | 1069.41 | 842.91 |
| C-0229 | 16 | 384 | 576 | 1024 | 1 | 67.50 | 1.03 | 8.50 | 32.12 | 2.83 | 111.98 | 5.72 | 1.45 | 512.00 | 338.48 | 1287.50 | 1061.00 |
| C-0230 | 16 | 384 | 576 | 1024 | 2 | 67.50 | 1.03 | 17.00 | 32.12 | 2.83 | 120.48 | 5.31 | 1.35 | 512.00 | 346.98 | 1279.00 | 1052.50 |
| C-0231 | 16 | 384 | 576 | 4096 | 1 | 67.50 | 4.12 | 8.50 | 128.50 | 2.83 | 211.45 | 3.03 | 0.77 | 512.00 | 437.95 | 1188.03 | 961.53 |
| C-0232 | 16 | 384 | 576 | 4096 | 2 | 67.50 | 4.12 | 17.00 | 128.50 | 2.83 | 219.95 | 2.91 | 0.74 | 512.00 | 446.45 | 1179.53 | 953.03 |
| C-0233 | 16 | 384 | 576 | 8192 | 1 | 67.50 | 8.25 | 8.50 | 257.00 | 2.83 | 344.08 | 1.86 | 0.47 | 512.00 | 570.58 | 1055.41 | 828.91 |
| C-0234 | 16 | 384 | 576 | 8192 | 2 | 67.50 | 8.25 | 17.00 | 257.00 | 2.83 | 352.58 | 1.82 | 0.46 | 512.00 | 579.08 | 1046.91 | 820.41 |
| C-0235 | 16 | 512 | 768 | 1024 | 1 | 90.00 | 1.03 | 8.50 | 32.12 | 2.83 | 134.48 | 4.76 | 1.21 | 512.00 | 360.98 | 1265.00 | 1038.50 |
| C-0236 | 16 | 512 | 768 | 1024 | 2 | 90.00 | 1.03 | 17.00 | 32.12 | 2.83 | 142.98 | 4.48 | 1.14 | 512.00 | 369.48 | 1256.50 | 1030.00 |
| C-0237 | 16 | 512 | 768 | 4096 | 1 | 90.00 | 4.12 | 8.50 | 128.50 | 2.83 | 233.95 | 2.74 | 0.69 | 512.00 | 460.45 | 1165.53 | 939.03 |
| C-0238 | 16 | 512 | 768 | 4096 | 2 | 90.00 | 4.12 | 17.00 | 128.50 | 2.83 | 242.45 | 2.64 | 0.67 | 512.00 | 468.95 | 1157.03 | 930.53 |
| C-0239 | 16 | 512 | 768 | 8192 | 1 | 90.00 | 8.25 | 8.50 | 257.00 | 2.83 | 366.58 | 1.75 | 0.44 | 512.00 | 593.08 | 1032.91 | 806.41 |
| C-0240 | 16 | 512 | 768 | 8192 | 2 | 90.00 | 8.25 | 17.00 | 257.00 | 2.83 | 375.08 | 1.71 | 0.43 | 512.00 | 601.58 | 1024.41 | 797.91 |

### C.3　封存历史 N=65,536 token
| 场景 | M | rK | rV | κ | anchor | factor MiB | EB MiB | anchor MiB | active×2 MiB | tail+sel MiB | post MiB | FP16比 | SAW比 | host raw MiB | seal情景 MiB | 余量post MiB | 余量seal MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-0241 | 4 | 64 | 96 | 1024 | 1 | 20.31 | 4.12 | 17.00 | 8.03 | 3.08 | 52.55 | 24.36 | 6.18 | 256.00 | 393.55 | 1346.94 | 1005.94 |
| C-0242 | 4 | 64 | 96 | 1024 | 2 | 20.31 | 4.12 | 34.00 | 8.03 | 3.08 | 69.55 | 18.40 | 4.67 | 256.00 | 410.55 | 1329.94 | 988.94 |
| C-0243 | 4 | 64 | 96 | 4096 | 1 | 20.31 | 16.50 | 17.00 | 32.12 | 3.08 | 89.02 | 14.38 | 3.65 | 256.00 | 430.02 | 1310.47 | 969.47 |
| C-0244 | 4 | 64 | 96 | 4096 | 2 | 20.31 | 16.50 | 34.00 | 32.12 | 3.08 | 106.02 | 12.07 | 3.07 | 256.00 | 447.02 | 1293.47 | 952.47 |
| C-0245 | 4 | 64 | 96 | 8192 | 1 | 20.31 | 33.00 | 17.00 | 64.25 | 3.08 | 137.64 | 9.30 | 2.36 | 256.00 | 478.64 | 1261.84 | 920.84 |
| C-0246 | 4 | 64 | 96 | 8192 | 2 | 20.31 | 33.00 | 34.00 | 64.25 | 3.08 | 154.64 | 8.28 | 2.10 | 256.00 | 495.64 | 1244.84 | 903.84 |
| C-0247 | 4 | 128 | 192 | 1024 | 1 | 40.62 | 4.12 | 17.00 | 8.03 | 3.08 | 72.86 | 17.57 | 4.46 | 256.00 | 413.86 | 1326.63 | 985.63 |
| C-0248 | 4 | 128 | 192 | 1024 | 2 | 40.62 | 4.12 | 34.00 | 8.03 | 3.08 | 89.86 | 14.24 | 3.62 | 256.00 | 430.86 | 1309.63 | 968.63 |
| C-0249 | 4 | 128 | 192 | 4096 | 1 | 40.62 | 16.50 | 17.00 | 32.12 | 3.08 | 109.33 | 11.71 | 2.97 | 256.00 | 450.33 | 1290.16 | 949.16 |
| C-0250 | 4 | 128 | 192 | 4096 | 2 | 40.62 | 16.50 | 34.00 | 32.12 | 3.08 | 126.33 | 10.13 | 2.57 | 256.00 | 467.33 | 1273.16 | 932.16 |
| C-0251 | 4 | 128 | 192 | 8192 | 1 | 40.62 | 33.00 | 17.00 | 64.25 | 3.08 | 157.95 | 8.10 | 2.06 | 256.00 | 498.95 | 1241.53 | 900.53 |
| C-0252 | 4 | 128 | 192 | 8192 | 2 | 40.62 | 33.00 | 34.00 | 64.25 | 3.08 | 174.95 | 7.32 | 1.86 | 256.00 | 515.95 | 1224.53 | 883.53 |
| C-0253 | 4 | 256 | 384 | 1024 | 1 | 81.25 | 4.12 | 17.00 | 8.03 | 3.08 | 113.48 | 11.28 | 2.86 | 256.00 | 454.48 | 1286.00 | 945.00 |
| C-0254 | 4 | 256 | 384 | 1024 | 2 | 81.25 | 4.12 | 34.00 | 8.03 | 3.08 | 130.48 | 9.81 | 2.49 | 256.00 | 471.48 | 1269.00 | 928.00 |
| C-0255 | 4 | 256 | 384 | 4096 | 1 | 81.25 | 16.50 | 17.00 | 32.12 | 3.08 | 149.95 | 8.54 | 2.17 | 256.00 | 490.95 | 1249.53 | 908.53 |
| C-0256 | 4 | 256 | 384 | 4096 | 2 | 81.25 | 16.50 | 34.00 | 32.12 | 3.08 | 166.95 | 7.67 | 1.95 | 256.00 | 507.95 | 1232.53 | 891.53 |
| C-0257 | 4 | 256 | 384 | 8192 | 1 | 81.25 | 33.00 | 17.00 | 64.25 | 3.08 | 198.58 | 6.45 | 1.64 | 256.00 | 539.58 | 1200.91 | 859.91 |
| C-0258 | 4 | 256 | 384 | 8192 | 2 | 81.25 | 33.00 | 34.00 | 64.25 | 3.08 | 215.58 | 5.94 | 1.51 | 256.00 | 556.58 | 1183.91 | 842.91 |
| C-0259 | 4 | 384 | 576 | 1024 | 1 | 121.88 | 4.12 | 17.00 | 8.03 | 3.08 | 154.11 | 8.31 | 2.11 | 256.00 | 495.11 | 1245.38 | 904.38 |
| C-0260 | 4 | 384 | 576 | 1024 | 2 | 121.88 | 4.12 | 34.00 | 8.03 | 3.08 | 171.11 | 7.48 | 1.90 | 256.00 | 512.11 | 1228.38 | 887.38 |
| C-0261 | 4 | 384 | 576 | 4096 | 1 | 121.88 | 16.50 | 17.00 | 32.12 | 3.08 | 190.58 | 6.72 | 1.71 | 256.00 | 531.58 | 1208.91 | 867.91 |
| C-0262 | 4 | 384 | 576 | 4096 | 2 | 121.88 | 16.50 | 34.00 | 32.12 | 3.08 | 207.58 | 6.17 | 1.57 | 256.00 | 548.58 | 1191.91 | 850.91 |
| C-0263 | 4 | 384 | 576 | 8192 | 1 | 121.88 | 33.00 | 17.00 | 64.25 | 3.08 | 239.20 | 5.35 | 1.36 | 256.00 | 580.20 | 1160.28 | 819.28 |
| C-0264 | 4 | 384 | 576 | 8192 | 2 | 121.88 | 33.00 | 34.00 | 64.25 | 3.08 | 256.20 | 5.00 | 1.27 | 256.00 | 597.20 | 1143.28 | 802.28 |
| C-0265 | 4 | 512 | 768 | 1024 | 1 | 162.50 | 4.12 | 17.00 | 8.03 | 3.08 | 194.73 | 6.57 | 1.67 | 256.00 | 535.73 | 1204.75 | 863.75 |
| C-0266 | 4 | 512 | 768 | 1024 | 2 | 162.50 | 4.12 | 34.00 | 8.03 | 3.08 | 211.73 | 6.05 | 1.53 | 256.00 | 552.73 | 1187.75 | 846.75 |
| C-0267 | 4 | 512 | 768 | 4096 | 1 | 162.50 | 16.50 | 17.00 | 32.12 | 3.08 | 231.20 | 5.54 | 1.41 | 256.00 | 572.20 | 1168.28 | 827.28 |
| C-0268 | 4 | 512 | 768 | 4096 | 2 | 162.50 | 16.50 | 34.00 | 32.12 | 3.08 | 248.20 | 5.16 | 1.31 | 256.00 | 589.20 | 1151.28 | 810.28 |
| C-0269 | 4 | 512 | 768 | 8192 | 1 | 162.50 | 33.00 | 17.00 | 64.25 | 3.08 | 279.83 | 4.57 | 1.16 | 256.00 | 620.83 | 1119.66 | 778.66 |
| C-0270 | 4 | 512 | 768 | 8192 | 2 | 162.50 | 33.00 | 34.00 | 64.25 | 3.08 | 296.83 | 4.31 | 1.09 | 256.00 | 637.83 | 1102.66 | 761.66 |
| C-0271 | 8 | 64 | 96 | 1024 | 1 | 20.62 | 3.09 | 17.00 | 16.06 | 3.08 | 59.86 | 21.38 | 5.43 | 512.00 | 416.86 | 1339.63 | 982.63 |
| C-0272 | 8 | 64 | 96 | 1024 | 2 | 20.62 | 3.09 | 34.00 | 16.06 | 3.08 | 76.86 | 16.65 | 4.23 | 512.00 | 433.86 | 1322.63 | 965.63 |
| C-0273 | 8 | 64 | 96 | 4096 | 1 | 20.62 | 12.38 | 17.00 | 64.25 | 3.08 | 117.33 | 10.91 | 2.77 | 512.00 | 474.33 | 1282.16 | 925.16 |
| C-0274 | 8 | 64 | 96 | 4096 | 2 | 20.62 | 12.38 | 34.00 | 64.25 | 3.08 | 134.33 | 9.53 | 2.42 | 512.00 | 491.33 | 1265.16 | 908.16 |
| C-0275 | 8 | 64 | 96 | 8192 | 1 | 20.62 | 24.75 | 17.00 | 128.50 | 3.08 | 193.95 | 6.60 | 1.68 | 512.00 | 550.95 | 1205.53 | 848.53 |
| C-0276 | 8 | 64 | 96 | 8192 | 2 | 20.62 | 24.75 | 34.00 | 128.50 | 3.08 | 210.95 | 6.07 | 1.54 | 512.00 | 567.95 | 1188.53 | 831.53 |
| C-0277 | 8 | 128 | 192 | 1024 | 1 | 41.25 | 3.09 | 17.00 | 16.06 | 3.08 | 80.48 | 15.90 | 4.04 | 512.00 | 437.48 | 1319.00 | 962.00 |
| C-0278 | 8 | 128 | 192 | 1024 | 2 | 41.25 | 3.09 | 34.00 | 16.06 | 3.08 | 97.48 | 13.13 | 3.33 | 512.00 | 454.48 | 1302.00 | 945.00 |
| C-0279 | 8 | 128 | 192 | 4096 | 1 | 41.25 | 12.38 | 17.00 | 64.25 | 3.08 | 137.95 | 9.28 | 2.36 | 512.00 | 494.95 | 1261.53 | 904.53 |
| C-0280 | 8 | 128 | 192 | 4096 | 2 | 41.25 | 12.38 | 34.00 | 64.25 | 3.08 | 154.95 | 8.26 | 2.10 | 512.00 | 511.95 | 1244.53 | 887.53 |
| C-0281 | 8 | 128 | 192 | 8192 | 1 | 41.25 | 24.75 | 17.00 | 128.50 | 3.08 | 214.58 | 5.97 | 1.51 | 512.00 | 571.58 | 1184.91 | 827.91 |
| C-0282 | 8 | 128 | 192 | 8192 | 2 | 41.25 | 24.75 | 34.00 | 128.50 | 3.08 | 231.58 | 5.53 | 1.40 | 512.00 | 588.58 | 1167.91 | 810.91 |
| C-0283 | 8 | 256 | 384 | 1024 | 1 | 82.50 | 3.09 | 17.00 | 16.06 | 3.08 | 121.73 | 10.51 | 2.67 | 512.00 | 478.73 | 1277.75 | 920.75 |
| C-0284 | 8 | 256 | 384 | 1024 | 2 | 82.50 | 3.09 | 34.00 | 16.06 | 3.08 | 138.73 | 9.23 | 2.34 | 512.00 | 495.73 | 1260.75 | 903.75 |
| C-0285 | 8 | 256 | 384 | 4096 | 1 | 82.50 | 12.38 | 17.00 | 64.25 | 3.08 | 179.20 | 7.14 | 1.81 | 512.00 | 536.20 | 1220.28 | 863.28 |
| C-0286 | 8 | 256 | 384 | 4096 | 2 | 82.50 | 12.38 | 34.00 | 64.25 | 3.08 | 196.20 | 6.52 | 1.66 | 512.00 | 553.20 | 1203.28 | 846.28 |
| C-0287 | 8 | 256 | 384 | 8192 | 1 | 82.50 | 24.75 | 17.00 | 128.50 | 3.08 | 255.83 | 5.00 | 1.27 | 512.00 | 612.83 | 1143.66 | 786.66 |
| C-0288 | 8 | 256 | 384 | 8192 | 2 | 82.50 | 24.75 | 34.00 | 128.50 | 3.08 | 272.83 | 4.69 | 1.19 | 512.00 | 629.83 | 1126.66 | 769.66 |
| C-0289 | 8 | 384 | 576 | 1024 | 1 | 123.75 | 3.09 | 17.00 | 16.06 | 3.08 | 162.98 | 7.85 | 1.99 | 512.00 | 519.98 | 1236.50 | 879.50 |
| C-0290 | 8 | 384 | 576 | 1024 | 2 | 123.75 | 3.09 | 34.00 | 16.06 | 3.08 | 179.98 | 7.11 | 1.81 | 512.00 | 536.98 | 1219.50 | 862.50 |
| C-0291 | 8 | 384 | 576 | 4096 | 1 | 123.75 | 12.38 | 17.00 | 64.25 | 3.08 | 220.45 | 5.81 | 1.47 | 512.00 | 577.45 | 1179.03 | 822.03 |
| C-0292 | 8 | 384 | 576 | 4096 | 2 | 123.75 | 12.38 | 34.00 | 64.25 | 3.08 | 237.45 | 5.39 | 1.37 | 512.00 | 594.45 | 1162.03 | 805.03 |
| C-0293 | 8 | 384 | 576 | 8192 | 1 | 123.75 | 24.75 | 17.00 | 128.50 | 3.08 | 297.08 | 4.31 | 1.09 | 512.00 | 654.08 | 1102.41 | 745.41 |
| C-0294 | 8 | 384 | 576 | 8192 | 2 | 123.75 | 24.75 | 34.00 | 128.50 | 3.08 | 314.08 | 4.08 | 1.03 | 512.00 | 671.08 | 1085.41 | 728.41 |
| C-0295 | 8 | 512 | 768 | 1024 | 1 | 165.00 | 3.09 | 17.00 | 16.06 | 3.08 | 204.23 | 6.27 | 1.59 | 512.00 | 561.23 | 1195.25 | 838.25 |
| C-0296 | 8 | 512 | 768 | 1024 | 2 | 165.00 | 3.09 | 34.00 | 16.06 | 3.08 | 221.23 | 5.79 | 1.47 | 512.00 | 578.23 | 1178.25 | 821.25 |
| C-0297 | 8 | 512 | 768 | 4096 | 1 | 165.00 | 12.38 | 17.00 | 64.25 | 3.08 | 261.70 | 4.89 | 1.24 | 512.00 | 618.70 | 1137.78 | 780.78 |
| C-0298 | 8 | 512 | 768 | 4096 | 2 | 165.00 | 12.38 | 34.00 | 64.25 | 3.08 | 278.70 | 4.59 | 1.17 | 512.00 | 635.70 | 1120.78 | 763.78 |
| C-0299 | 8 | 512 | 768 | 8192 | 1 | 165.00 | 24.75 | 17.00 | 128.50 | 3.08 | 338.33 | 3.78 | 0.96 | 512.00 | 695.33 | 1061.16 | 704.16 |
| C-0300 | 8 | 512 | 768 | 8192 | 2 | 165.00 | 24.75 | 34.00 | 128.50 | 3.08 | 355.33 | 3.60 | 0.91 | 512.00 | 712.33 | 1044.16 | 687.16 |
| C-0301 | 12 | 64 | 96 | 1024 | 1 | 20.94 | 2.06 | 17.00 | 24.09 | 3.08 | 67.17 | 19.06 | 4.84 | 768.00 | 440.17 | 1332.31 | 959.31 |
| C-0302 | 12 | 64 | 96 | 1024 | 2 | 20.94 | 2.06 | 34.00 | 24.09 | 3.08 | 84.17 | 15.21 | 3.86 | 768.00 | 457.17 | 1315.31 | 942.31 |
| C-0303 | 12 | 64 | 96 | 4096 | 1 | 20.94 | 8.25 | 17.00 | 96.38 | 3.08 | 145.64 | 8.79 | 2.23 | 768.00 | 518.64 | 1253.84 | 880.84 |
| C-0304 | 12 | 64 | 96 | 4096 | 2 | 20.94 | 8.25 | 34.00 | 96.38 | 3.08 | 162.64 | 7.87 | 2.00 | 768.00 | 535.64 | 1236.84 | 863.84 |
| C-0305 | 12 | 64 | 96 | 8192 | 1 | 20.94 | 16.50 | 17.00 | 192.75 | 3.08 | 250.27 | 5.11 | 1.30 | 768.00 | 623.27 | 1149.22 | 776.22 |
| C-0306 | 12 | 64 | 96 | 8192 | 2 | 20.94 | 16.50 | 34.00 | 192.75 | 3.08 | 267.27 | 4.79 | 1.22 | 768.00 | 640.27 | 1132.22 | 759.22 |
| C-0307 | 12 | 128 | 192 | 1024 | 1 | 41.88 | 2.06 | 17.00 | 24.09 | 3.08 | 88.11 | 14.53 | 3.69 | 768.00 | 461.11 | 1311.38 | 938.38 |
| C-0308 | 12 | 128 | 192 | 1024 | 2 | 41.88 | 2.06 | 34.00 | 24.09 | 3.08 | 105.11 | 12.18 | 3.09 | 768.00 | 478.11 | 1294.38 | 921.38 |
| C-0309 | 12 | 128 | 192 | 4096 | 1 | 41.88 | 8.25 | 17.00 | 96.38 | 3.08 | 166.58 | 7.68 | 1.95 | 768.00 | 539.58 | 1232.91 | 859.91 |
| C-0310 | 12 | 128 | 192 | 4096 | 2 | 41.88 | 8.25 | 34.00 | 96.38 | 3.08 | 183.58 | 6.97 | 1.77 | 768.00 | 556.58 | 1215.91 | 842.91 |
| C-0311 | 12 | 128 | 192 | 8192 | 1 | 41.88 | 16.50 | 17.00 | 192.75 | 3.08 | 271.20 | 4.72 | 1.20 | 768.00 | 644.20 | 1128.28 | 755.28 |
| C-0312 | 12 | 128 | 192 | 8192 | 2 | 41.88 | 16.50 | 34.00 | 192.75 | 3.08 | 288.20 | 4.44 | 1.13 | 768.00 | 661.20 | 1111.28 | 738.28 |
| C-0313 | 12 | 256 | 384 | 1024 | 1 | 83.75 | 2.06 | 17.00 | 24.09 | 3.08 | 129.98 | 9.85 | 2.50 | 768.00 | 502.98 | 1269.50 | 896.50 |
| C-0314 | 12 | 256 | 384 | 1024 | 2 | 83.75 | 2.06 | 34.00 | 24.09 | 3.08 | 146.98 | 8.71 | 2.21 | 768.00 | 519.98 | 1252.50 | 879.50 |
| C-0315 | 12 | 256 | 384 | 4096 | 1 | 83.75 | 8.25 | 17.00 | 96.38 | 3.08 | 208.45 | 6.14 | 1.56 | 768.00 | 581.45 | 1191.03 | 818.03 |
| C-0316 | 12 | 256 | 384 | 4096 | 2 | 83.75 | 8.25 | 34.00 | 96.38 | 3.08 | 225.45 | 5.68 | 1.44 | 768.00 | 598.45 | 1174.03 | 801.03 |
| C-0317 | 12 | 256 | 384 | 8192 | 1 | 83.75 | 16.50 | 17.00 | 192.75 | 3.08 | 313.08 | 4.09 | 1.04 | 768.00 | 686.08 | 1086.41 | 713.41 |
| C-0318 | 12 | 256 | 384 | 8192 | 2 | 83.75 | 16.50 | 34.00 | 192.75 | 3.08 | 330.08 | 3.88 | 0.98 | 768.00 | 703.08 | 1069.41 | 696.41 |
| C-0319 | 12 | 384 | 576 | 1024 | 1 | 125.62 | 2.06 | 17.00 | 24.09 | 3.08 | 171.86 | 7.45 | 1.89 | 768.00 | 544.86 | 1227.63 | 854.63 |
| C-0320 | 12 | 384 | 576 | 1024 | 2 | 125.62 | 2.06 | 34.00 | 24.09 | 3.08 | 188.86 | 6.78 | 1.72 | 768.00 | 561.86 | 1210.63 | 837.63 |
| C-0321 | 12 | 384 | 576 | 4096 | 1 | 125.62 | 8.25 | 17.00 | 96.38 | 3.08 | 250.33 | 5.11 | 1.30 | 768.00 | 623.33 | 1149.16 | 776.16 |
| C-0322 | 12 | 384 | 576 | 4096 | 2 | 125.62 | 8.25 | 34.00 | 96.38 | 3.08 | 267.33 | 4.79 | 1.22 | 768.00 | 640.33 | 1132.16 | 759.16 |
| C-0323 | 12 | 384 | 576 | 8192 | 1 | 125.62 | 16.50 | 17.00 | 192.75 | 3.08 | 354.95 | 3.61 | 0.92 | 768.00 | 727.95 | 1044.53 | 671.53 |
| C-0324 | 12 | 384 | 576 | 8192 | 2 | 125.62 | 16.50 | 34.00 | 192.75 | 3.08 | 371.95 | 3.44 | 0.87 | 768.00 | 744.95 | 1027.53 | 654.53 |
| C-0325 | 12 | 512 | 768 | 1024 | 1 | 167.50 | 2.06 | 17.00 | 24.09 | 3.08 | 213.73 | 5.99 | 1.52 | 768.00 | 586.73 | 1185.75 | 812.75 |
| C-0326 | 12 | 512 | 768 | 1024 | 2 | 167.50 | 2.06 | 34.00 | 24.09 | 3.08 | 230.73 | 5.55 | 1.41 | 768.00 | 603.73 | 1168.75 | 795.75 |
| C-0327 | 12 | 512 | 768 | 4096 | 1 | 167.50 | 8.25 | 17.00 | 96.38 | 3.08 | 292.20 | 4.38 | 1.11 | 768.00 | 665.20 | 1107.28 | 734.28 |
| C-0328 | 12 | 512 | 768 | 4096 | 2 | 167.50 | 8.25 | 34.00 | 96.38 | 3.08 | 309.20 | 4.14 | 1.05 | 768.00 | 682.20 | 1090.28 | 717.28 |
| C-0329 | 12 | 512 | 768 | 8192 | 1 | 167.50 | 16.50 | 17.00 | 192.75 | 3.08 | 396.83 | 3.23 | 0.82 | 768.00 | 769.83 | 1002.66 | 629.66 |
| C-0330 | 12 | 512 | 768 | 8192 | 2 | 167.50 | 16.50 | 34.00 | 192.75 | 3.08 | 413.83 | 3.09 | 0.79 | 768.00 | 786.83 | 985.66 | 612.66 |
| C-0331 | 16 | 64 | 96 | 1024 | 1 | 21.25 | 1.03 | 17.00 | 32.12 | 3.08 | 74.48 | 17.18 | 4.36 | 1024.00 | 463.48 | 1325.00 | 936.00 |
| C-0332 | 16 | 64 | 96 | 1024 | 2 | 21.25 | 1.03 | 34.00 | 32.12 | 3.08 | 91.48 | 13.99 | 3.55 | 1024.00 | 480.48 | 1308.00 | 919.00 |
| C-0333 | 16 | 64 | 96 | 4096 | 1 | 21.25 | 4.12 | 17.00 | 128.50 | 3.08 | 173.95 | 7.36 | 1.87 | 1024.00 | 562.95 | 1225.53 | 836.53 |
| C-0334 | 16 | 64 | 96 | 4096 | 2 | 21.25 | 4.12 | 34.00 | 128.50 | 3.08 | 190.95 | 6.70 | 1.70 | 1024.00 | 579.95 | 1208.53 | 819.53 |
| C-0335 | 16 | 64 | 96 | 8192 | 1 | 21.25 | 8.25 | 17.00 | 257.00 | 3.08 | 306.58 | 4.18 | 1.06 | 1024.00 | 695.58 | 1092.91 | 703.91 |
| C-0336 | 16 | 64 | 96 | 8192 | 2 | 21.25 | 8.25 | 34.00 | 257.00 | 3.08 | 323.58 | 3.96 | 1.00 | 1024.00 | 712.58 | 1075.91 | 686.91 |
| C-0337 | 16 | 128 | 192 | 1024 | 1 | 42.50 | 1.03 | 17.00 | 32.12 | 3.08 | 95.73 | 13.37 | 3.39 | 1024.00 | 484.73 | 1303.75 | 914.75 |
| C-0338 | 16 | 128 | 192 | 1024 | 2 | 42.50 | 1.03 | 34.00 | 32.12 | 3.08 | 112.73 | 11.35 | 2.88 | 1024.00 | 501.73 | 1286.75 | 897.75 |
| C-0339 | 16 | 128 | 192 | 4096 | 1 | 42.50 | 4.12 | 17.00 | 128.50 | 3.08 | 195.20 | 6.56 | 1.66 | 1024.00 | 584.20 | 1204.28 | 815.28 |
| C-0340 | 16 | 128 | 192 | 4096 | 2 | 42.50 | 4.12 | 34.00 | 128.50 | 3.08 | 212.20 | 6.03 | 1.53 | 1024.00 | 601.20 | 1187.28 | 798.28 |
| C-0341 | 16 | 128 | 192 | 8192 | 1 | 42.50 | 8.25 | 17.00 | 257.00 | 3.08 | 327.83 | 3.90 | 0.99 | 1024.00 | 716.83 | 1071.66 | 682.66 |
| C-0342 | 16 | 128 | 192 | 8192 | 2 | 42.50 | 8.25 | 34.00 | 257.00 | 3.08 | 344.83 | 3.71 | 0.94 | 1024.00 | 733.83 | 1054.66 | 665.66 |
| C-0343 | 16 | 256 | 384 | 1024 | 1 | 85.00 | 1.03 | 17.00 | 32.12 | 3.08 | 138.23 | 9.26 | 2.35 | 1024.00 | 527.23 | 1261.25 | 872.25 |
| C-0344 | 16 | 256 | 384 | 1024 | 2 | 85.00 | 1.03 | 34.00 | 32.12 | 3.08 | 155.23 | 8.25 | 2.09 | 1024.00 | 544.23 | 1244.25 | 855.25 |
| C-0345 | 16 | 256 | 384 | 4096 | 1 | 85.00 | 4.12 | 17.00 | 128.50 | 3.08 | 237.70 | 5.38 | 1.37 | 1024.00 | 626.70 | 1161.78 | 772.78 |
| C-0346 | 16 | 256 | 384 | 4096 | 2 | 85.00 | 4.12 | 34.00 | 128.50 | 3.08 | 254.70 | 5.03 | 1.28 | 1024.00 | 643.70 | 1144.78 | 755.78 |
| C-0347 | 16 | 256 | 384 | 8192 | 1 | 85.00 | 8.25 | 17.00 | 257.00 | 3.08 | 370.33 | 3.46 | 0.88 | 1024.00 | 759.33 | 1029.16 | 640.16 |
| C-0348 | 16 | 256 | 384 | 8192 | 2 | 85.00 | 8.25 | 34.00 | 257.00 | 3.08 | 387.33 | 3.30 | 0.84 | 1024.00 | 776.33 | 1012.16 | 623.16 |
| C-0349 | 16 | 384 | 576 | 1024 | 1 | 127.50 | 1.03 | 17.00 | 32.12 | 3.08 | 180.73 | 7.08 | 1.80 | 1024.00 | 569.73 | 1218.75 | 829.75 |
| C-0350 | 16 | 384 | 576 | 1024 | 2 | 127.50 | 1.03 | 34.00 | 32.12 | 3.08 | 197.73 | 6.47 | 1.64 | 1024.00 | 586.73 | 1201.75 | 812.75 |
| C-0351 | 16 | 384 | 576 | 4096 | 1 | 127.50 | 4.12 | 17.00 | 128.50 | 3.08 | 280.20 | 4.57 | 1.16 | 1024.00 | 669.20 | 1119.28 | 730.28 |
| C-0352 | 16 | 384 | 576 | 4096 | 2 | 127.50 | 4.12 | 34.00 | 128.50 | 3.08 | 297.20 | 4.31 | 1.09 | 1024.00 | 686.20 | 1102.28 | 713.28 |
| C-0353 | 16 | 384 | 576 | 8192 | 1 | 127.50 | 8.25 | 17.00 | 257.00 | 3.08 | 412.83 | 3.10 | 0.79 | 1024.00 | 801.83 | 986.66 | 597.66 |
| C-0354 | 16 | 384 | 576 | 8192 | 2 | 127.50 | 8.25 | 34.00 | 257.00 | 3.08 | 429.83 | 2.98 | 0.76 | 1024.00 | 818.83 | 969.66 | 580.66 |
| C-0355 | 16 | 512 | 768 | 1024 | 1 | 170.00 | 1.03 | 17.00 | 32.12 | 3.08 | 223.23 | 5.73 | 1.46 | 1024.00 | 612.23 | 1176.25 | 787.25 |
| C-0356 | 16 | 512 | 768 | 1024 | 2 | 170.00 | 1.03 | 34.00 | 32.12 | 3.08 | 240.23 | 5.33 | 1.35 | 1024.00 | 629.23 | 1159.25 | 770.25 |
| C-0357 | 16 | 512 | 768 | 4096 | 1 | 170.00 | 4.12 | 17.00 | 128.50 | 3.08 | 322.70 | 3.97 | 1.01 | 1024.00 | 711.70 | 1076.78 | 687.78 |
| C-0358 | 16 | 512 | 768 | 4096 | 2 | 170.00 | 4.12 | 34.00 | 128.50 | 3.08 | 339.70 | 3.77 | 0.96 | 1024.00 | 728.70 | 1059.78 | 670.78 |
| C-0359 | 16 | 512 | 768 | 8192 | 1 | 170.00 | 8.25 | 17.00 | 257.00 | 3.08 | 455.33 | 2.81 | 0.71 | 1024.00 | 844.33 | 944.16 | 555.16 |
| C-0360 | 16 | 512 | 768 | 8192 | 2 | 170.00 | 8.25 | 34.00 | 257.00 | 3.08 | 472.33 | 2.71 | 0.69 | 1024.00 | 861.33 | 927.16 | 538.16 |

### C.4　封存历史 N=131,072 token
| 场景 | M | rK | rV | κ | anchor | factor MiB | EB MiB | anchor MiB | active×2 MiB | tail+sel MiB | post MiB | FP16比 | SAW比 | host raw MiB | seal情景 MiB | 余量post MiB | 余量seal MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-0361 | 4 | 64 | 96 | 1024 | 1 | 40.31 | 4.12 | 34.00 | 8.03 | 3.58 | 90.05 | 28.43 | 7.22 | 512.00 | 756.05 | 1309.44 | 643.44 |
| C-0362 | 4 | 64 | 96 | 1024 | 2 | 40.31 | 4.12 | 68.00 | 8.03 | 3.58 | 124.05 | 20.64 | 5.24 | 512.00 | 790.05 | 1275.44 | 609.44 |
| C-0363 | 4 | 64 | 96 | 4096 | 1 | 40.31 | 16.50 | 34.00 | 32.12 | 3.58 | 126.52 | 20.23 | 5.14 | 512.00 | 792.52 | 1272.97 | 606.97 |
| C-0364 | 4 | 64 | 96 | 4096 | 2 | 40.31 | 16.50 | 68.00 | 32.12 | 3.58 | 160.52 | 15.95 | 4.05 | 512.00 | 826.52 | 1238.97 | 572.97 |
| C-0365 | 4 | 64 | 96 | 8192 | 1 | 40.31 | 33.00 | 34.00 | 64.25 | 3.58 | 175.14 | 14.62 | 3.71 | 512.00 | 841.14 | 1224.34 | 558.34 |
| C-0366 | 4 | 64 | 96 | 8192 | 2 | 40.31 | 33.00 | 68.00 | 64.25 | 3.58 | 209.14 | 12.24 | 3.11 | 512.00 | 875.14 | 1190.34 | 524.34 |
| C-0367 | 4 | 128 | 192 | 1024 | 1 | 80.62 | 4.12 | 34.00 | 8.03 | 3.58 | 130.36 | 19.64 | 4.99 | 512.00 | 796.36 | 1269.13 | 603.13 |
| C-0368 | 4 | 128 | 192 | 1024 | 2 | 80.62 | 4.12 | 68.00 | 8.03 | 3.58 | 164.36 | 15.58 | 3.95 | 512.00 | 830.36 | 1235.13 | 569.13 |
| C-0369 | 4 | 128 | 192 | 4096 | 1 | 80.62 | 16.50 | 34.00 | 32.12 | 3.58 | 166.83 | 15.35 | 3.90 | 512.00 | 832.83 | 1232.66 | 566.66 |
| C-0370 | 4 | 128 | 192 | 4096 | 2 | 80.62 | 16.50 | 68.00 | 32.12 | 3.58 | 200.83 | 12.75 | 3.24 | 512.00 | 866.83 | 1198.66 | 532.66 |
| C-0371 | 4 | 128 | 192 | 8192 | 1 | 80.62 | 33.00 | 34.00 | 64.25 | 3.58 | 215.45 | 11.88 | 3.02 | 512.00 | 881.45 | 1184.03 | 518.03 |
| C-0372 | 4 | 128 | 192 | 8192 | 2 | 80.62 | 33.00 | 68.00 | 64.25 | 3.58 | 249.45 | 10.26 | 2.61 | 512.00 | 915.45 | 1150.03 | 484.03 |
| C-0373 | 4 | 256 | 384 | 1024 | 1 | 161.25 | 4.12 | 34.00 | 8.03 | 3.58 | 210.98 | 12.13 | 3.08 | 512.00 | 876.98 | 1188.50 | 522.50 |
| C-0374 | 4 | 256 | 384 | 1024 | 2 | 161.25 | 4.12 | 68.00 | 8.03 | 3.58 | 244.98 | 10.45 | 2.65 | 512.00 | 910.98 | 1154.50 | 488.50 |
| C-0375 | 4 | 256 | 384 | 4096 | 1 | 161.25 | 16.50 | 34.00 | 32.12 | 3.58 | 247.45 | 10.35 | 2.63 | 512.00 | 913.45 | 1152.03 | 486.03 |
| C-0376 | 4 | 256 | 384 | 4096 | 2 | 161.25 | 16.50 | 68.00 | 32.12 | 3.58 | 281.45 | 9.10 | 2.31 | 512.00 | 947.45 | 1118.03 | 452.03 |
| C-0377 | 4 | 256 | 384 | 8192 | 1 | 161.25 | 33.00 | 34.00 | 64.25 | 3.58 | 296.08 | 8.65 | 2.20 | 512.00 | 962.08 | 1103.41 | 437.41 |
| C-0378 | 4 | 256 | 384 | 8192 | 2 | 161.25 | 33.00 | 68.00 | 64.25 | 3.58 | 330.08 | 7.76 | 1.97 | 512.00 | 996.08 | 1069.41 | 403.41 |
| C-0379 | 4 | 384 | 576 | 1024 | 1 | 241.88 | 4.12 | 34.00 | 8.03 | 3.58 | 291.61 | 8.78 | 2.23 | 512.00 | 957.61 | 1107.88 | 441.88 |
| C-0380 | 4 | 384 | 576 | 1024 | 2 | 241.88 | 4.12 | 68.00 | 8.03 | 3.58 | 325.61 | 7.86 | 2.00 | 512.00 | 991.61 | 1073.88 | 407.88 |
| C-0381 | 4 | 384 | 576 | 4096 | 1 | 241.88 | 16.50 | 34.00 | 32.12 | 3.58 | 328.08 | 7.80 | 1.98 | 512.00 | 994.08 | 1071.41 | 405.41 |
| C-0382 | 4 | 384 | 576 | 4096 | 2 | 241.88 | 16.50 | 68.00 | 32.12 | 3.58 | 362.08 | 7.07 | 1.80 | 512.00 | 1028.08 | 1037.41 | 371.41 |
| C-0383 | 4 | 384 | 576 | 8192 | 1 | 241.88 | 33.00 | 34.00 | 64.25 | 3.58 | 376.70 | 6.80 | 1.73 | 512.00 | 1042.70 | 1022.78 | 356.78 |
| C-0384 | 4 | 384 | 576 | 8192 | 2 | 241.88 | 33.00 | 68.00 | 64.25 | 3.58 | 410.70 | 6.23 | 1.58 | 512.00 | 1076.70 | 988.78 | 322.78 |
| C-0385 | 4 | 512 | 768 | 1024 | 1 | 322.50 | 4.12 | 34.00 | 8.03 | 3.58 | 372.23 | 6.88 | 1.75 | 512.00 | 1038.23 | 1027.25 | 361.25 |
| C-0386 | 4 | 512 | 768 | 1024 | 2 | 322.50 | 4.12 | 68.00 | 8.03 | 3.58 | 406.23 | 6.30 | 1.60 | 512.00 | 1072.23 | 993.25 | 327.25 |
| C-0387 | 4 | 512 | 768 | 4096 | 1 | 322.50 | 16.50 | 34.00 | 32.12 | 3.58 | 408.70 | 6.26 | 1.59 | 512.00 | 1074.70 | 990.78 | 324.78 |
| C-0388 | 4 | 512 | 768 | 4096 | 2 | 322.50 | 16.50 | 68.00 | 32.12 | 3.58 | 442.70 | 5.78 | 1.47 | 512.00 | 1108.70 | 956.78 | 290.78 |
| C-0389 | 4 | 512 | 768 | 8192 | 1 | 322.50 | 33.00 | 34.00 | 64.25 | 3.58 | 457.33 | 5.60 | 1.42 | 512.00 | 1123.33 | 942.16 | 276.16 |
| C-0390 | 4 | 512 | 768 | 8192 | 2 | 322.50 | 33.00 | 68.00 | 64.25 | 3.58 | 491.33 | 5.21 | 1.32 | 512.00 | 1157.33 | 908.16 | 242.16 |
| C-0391 | 8 | 64 | 96 | 1024 | 1 | 40.62 | 3.09 | 34.00 | 16.06 | 3.58 | 97.36 | 26.29 | 6.68 | 1024.00 | 779.36 | 1302.13 | 620.13 |
| C-0392 | 8 | 64 | 96 | 1024 | 2 | 40.62 | 3.09 | 68.00 | 16.06 | 3.58 | 131.36 | 19.49 | 4.95 | 1024.00 | 813.36 | 1268.13 | 586.13 |
| C-0393 | 8 | 64 | 96 | 4096 | 1 | 40.62 | 12.38 | 34.00 | 64.25 | 3.58 | 154.83 | 16.53 | 4.20 | 1024.00 | 836.83 | 1244.66 | 562.66 |
| C-0394 | 8 | 64 | 96 | 4096 | 2 | 40.62 | 12.38 | 68.00 | 64.25 | 3.58 | 188.83 | 13.56 | 3.44 | 1024.00 | 870.83 | 1210.66 | 528.66 |
| C-0395 | 8 | 64 | 96 | 8192 | 1 | 40.62 | 24.75 | 34.00 | 128.50 | 3.58 | 231.45 | 11.06 | 2.81 | 1024.00 | 913.45 | 1168.03 | 486.03 |
| C-0396 | 8 | 64 | 96 | 8192 | 2 | 40.62 | 24.75 | 68.00 | 128.50 | 3.58 | 265.45 | 9.64 | 2.45 | 1024.00 | 947.45 | 1134.03 | 452.03 |
| C-0397 | 8 | 128 | 192 | 1024 | 1 | 81.25 | 3.09 | 34.00 | 16.06 | 3.58 | 137.98 | 18.55 | 4.71 | 1024.00 | 819.98 | 1261.50 | 579.50 |
| C-0398 | 8 | 128 | 192 | 1024 | 2 | 81.25 | 3.09 | 68.00 | 16.06 | 3.58 | 171.98 | 14.89 | 3.78 | 1024.00 | 853.98 | 1227.50 | 545.50 |
| C-0399 | 8 | 128 | 192 | 4096 | 1 | 81.25 | 12.38 | 34.00 | 64.25 | 3.58 | 195.45 | 13.10 | 3.33 | 1024.00 | 877.45 | 1204.03 | 522.03 |
| C-0400 | 8 | 128 | 192 | 4096 | 2 | 81.25 | 12.38 | 68.00 | 64.25 | 3.58 | 229.45 | 11.16 | 2.83 | 1024.00 | 911.45 | 1170.03 | 488.03 |
| C-0401 | 8 | 128 | 192 | 8192 | 1 | 81.25 | 24.75 | 34.00 | 128.50 | 3.58 | 272.08 | 9.41 | 2.39 | 1024.00 | 954.08 | 1127.41 | 445.41 |
| C-0402 | 8 | 128 | 192 | 8192 | 2 | 81.25 | 24.75 | 68.00 | 128.50 | 3.58 | 306.08 | 8.36 | 2.12 | 1024.00 | 988.08 | 1093.41 | 411.41 |
| C-0403 | 8 | 256 | 384 | 1024 | 1 | 162.50 | 3.09 | 34.00 | 16.06 | 3.58 | 219.23 | 11.68 | 2.96 | 1024.00 | 901.23 | 1180.25 | 498.25 |
| C-0404 | 8 | 256 | 384 | 1024 | 2 | 162.50 | 3.09 | 68.00 | 16.06 | 3.58 | 253.23 | 10.11 | 2.57 | 1024.00 | 935.23 | 1146.25 | 464.25 |
| C-0405 | 8 | 256 | 384 | 4096 | 1 | 162.50 | 12.38 | 34.00 | 64.25 | 3.58 | 276.70 | 9.25 | 2.35 | 1024.00 | 958.70 | 1122.78 | 440.78 |
| C-0406 | 8 | 256 | 384 | 4096 | 2 | 162.50 | 12.38 | 68.00 | 64.25 | 3.58 | 310.70 | 8.24 | 2.09 | 1024.00 | 992.70 | 1088.78 | 406.78 |
| C-0407 | 8 | 256 | 384 | 8192 | 1 | 162.50 | 24.75 | 34.00 | 128.50 | 3.58 | 353.33 | 7.25 | 1.84 | 1024.00 | 1035.33 | 1046.16 | 364.16 |
| C-0408 | 8 | 256 | 384 | 8192 | 2 | 162.50 | 24.75 | 68.00 | 128.50 | 3.58 | 387.33 | 6.61 | 1.68 | 1024.00 | 1069.33 | 1012.16 | 330.16 |
| C-0409 | 8 | 384 | 576 | 1024 | 1 | 243.75 | 3.09 | 34.00 | 16.06 | 3.58 | 300.48 | 8.52 | 2.16 | 1024.00 | 982.48 | 1099.00 | 417.00 |
| C-0410 | 8 | 384 | 576 | 1024 | 2 | 243.75 | 3.09 | 68.00 | 16.06 | 3.58 | 334.48 | 7.65 | 1.94 | 1024.00 | 1016.48 | 1065.00 | 383.00 |
| C-0411 | 8 | 384 | 576 | 4096 | 1 | 243.75 | 12.38 | 34.00 | 64.25 | 3.58 | 357.95 | 7.15 | 1.82 | 1024.00 | 1039.95 | 1041.53 | 359.53 |
| C-0412 | 8 | 384 | 576 | 4096 | 2 | 243.75 | 12.38 | 68.00 | 64.25 | 3.58 | 391.95 | 6.53 | 1.66 | 1024.00 | 1073.95 | 1007.53 | 325.53 |
| C-0413 | 8 | 384 | 576 | 8192 | 1 | 243.75 | 24.75 | 34.00 | 128.50 | 3.58 | 434.58 | 5.89 | 1.50 | 1024.00 | 1116.58 | 964.91 | 282.91 |
| C-0414 | 8 | 384 | 576 | 8192 | 2 | 243.75 | 24.75 | 68.00 | 128.50 | 3.58 | 468.58 | 5.46 | 1.39 | 1024.00 | 1150.58 | 930.91 | 248.91 |
| C-0415 | 8 | 512 | 768 | 1024 | 1 | 325.00 | 3.09 | 34.00 | 16.06 | 3.58 | 381.73 | 6.71 | 1.70 | 1024.00 | 1063.73 | 1017.75 | 335.75 |
| C-0416 | 8 | 512 | 768 | 1024 | 2 | 325.00 | 3.09 | 68.00 | 16.06 | 3.58 | 415.73 | 6.16 | 1.56 | 1024.00 | 1097.73 | 983.75 | 301.75 |
| C-0417 | 8 | 512 | 768 | 4096 | 1 | 325.00 | 12.38 | 34.00 | 64.25 | 3.58 | 439.20 | 5.83 | 1.48 | 1024.00 | 1121.20 | 960.28 | 278.28 |
| C-0418 | 8 | 512 | 768 | 4096 | 2 | 325.00 | 12.38 | 68.00 | 64.25 | 3.58 | 473.20 | 5.41 | 1.37 | 1024.00 | 1155.20 | 926.28 | 244.28 |
| C-0419 | 8 | 512 | 768 | 8192 | 1 | 325.00 | 24.75 | 34.00 | 128.50 | 3.58 | 515.83 | 4.96 | 1.26 | 1024.00 | 1197.83 | 883.66 | 201.66 |
| C-0420 | 8 | 512 | 768 | 8192 | 2 | 325.00 | 24.75 | 68.00 | 128.50 | 3.58 | 549.83 | 4.66 | 1.18 | 1024.00 | 1231.83 | 849.66 | 167.66 |
| C-0421 | 12 | 64 | 96 | 1024 | 1 | 40.94 | 2.06 | 34.00 | 24.09 | 3.58 | 104.67 | 24.46 | 6.21 | 1536.00 | 802.67 | 1294.81 | 596.81 |
| C-0422 | 12 | 64 | 96 | 1024 | 2 | 40.94 | 2.06 | 68.00 | 24.09 | 3.58 | 138.67 | 18.46 | 4.69 | 1536.00 | 836.67 | 1260.81 | 562.81 |
| C-0423 | 12 | 64 | 96 | 4096 | 1 | 40.94 | 8.25 | 34.00 | 96.38 | 3.58 | 183.14 | 13.98 | 3.55 | 1536.00 | 881.14 | 1216.34 | 518.34 |
| C-0424 | 12 | 64 | 96 | 4096 | 2 | 40.94 | 8.25 | 68.00 | 96.38 | 3.58 | 217.14 | 11.79 | 2.99 | 1536.00 | 915.14 | 1182.34 | 484.34 |
| C-0425 | 12 | 64 | 96 | 8192 | 1 | 40.94 | 16.50 | 34.00 | 192.75 | 3.58 | 287.77 | 8.90 | 2.26 | 1536.00 | 985.77 | 1111.72 | 413.72 |
| C-0426 | 12 | 64 | 96 | 8192 | 2 | 40.94 | 16.50 | 68.00 | 192.75 | 3.58 | 321.77 | 7.96 | 2.02 | 1536.00 | 1019.77 | 1077.72 | 379.72 |
| C-0427 | 12 | 128 | 192 | 1024 | 1 | 81.88 | 2.06 | 34.00 | 24.09 | 3.58 | 145.61 | 17.58 | 4.46 | 1536.00 | 843.61 | 1253.88 | 555.88 |
| C-0428 | 12 | 128 | 192 | 1024 | 2 | 81.88 | 2.06 | 68.00 | 24.09 | 3.58 | 179.61 | 14.25 | 3.62 | 1536.00 | 877.61 | 1219.88 | 521.88 |
| C-0429 | 12 | 128 | 192 | 4096 | 1 | 81.88 | 8.25 | 34.00 | 96.38 | 3.58 | 224.08 | 11.42 | 2.90 | 1536.00 | 922.08 | 1175.41 | 477.41 |
| C-0430 | 12 | 128 | 192 | 4096 | 2 | 81.88 | 8.25 | 68.00 | 96.38 | 3.58 | 258.08 | 9.92 | 2.52 | 1536.00 | 956.08 | 1141.41 | 443.41 |
| C-0431 | 12 | 128 | 192 | 8192 | 1 | 81.88 | 16.50 | 34.00 | 192.75 | 3.58 | 328.70 | 7.79 | 1.98 | 1536.00 | 1026.70 | 1070.78 | 372.78 |
| C-0432 | 12 | 128 | 192 | 8192 | 2 | 81.88 | 16.50 | 68.00 | 192.75 | 3.58 | 362.70 | 7.06 | 1.79 | 1536.00 | 1060.70 | 1036.78 | 338.78 |
| C-0433 | 12 | 256 | 384 | 1024 | 1 | 163.75 | 2.06 | 34.00 | 24.09 | 3.58 | 227.48 | 11.25 | 2.86 | 1536.00 | 925.48 | 1172.00 | 474.00 |
| C-0434 | 12 | 256 | 384 | 1024 | 2 | 163.75 | 2.06 | 68.00 | 24.09 | 3.58 | 261.48 | 9.79 | 2.49 | 1536.00 | 959.48 | 1138.00 | 440.00 |
| C-0435 | 12 | 256 | 384 | 4096 | 1 | 163.75 | 8.25 | 34.00 | 96.38 | 3.58 | 305.95 | 8.37 | 2.12 | 1536.00 | 1003.95 | 1093.53 | 395.53 |
| C-0436 | 12 | 256 | 384 | 4096 | 2 | 163.75 | 8.25 | 68.00 | 96.38 | 3.58 | 339.95 | 7.53 | 1.91 | 1536.00 | 1037.95 | 1059.53 | 361.53 |
| C-0437 | 12 | 256 | 384 | 8192 | 1 | 163.75 | 16.50 | 34.00 | 192.75 | 3.58 | 410.58 | 6.24 | 1.58 | 1536.00 | 1108.58 | 988.91 | 290.91 |
| C-0438 | 12 | 256 | 384 | 8192 | 2 | 163.75 | 16.50 | 68.00 | 192.75 | 3.58 | 444.58 | 5.76 | 1.46 | 1536.00 | 1142.58 | 954.91 | 256.91 |
| C-0439 | 12 | 384 | 576 | 1024 | 1 | 245.62 | 2.06 | 34.00 | 24.09 | 3.58 | 309.36 | 8.28 | 2.10 | 1536.00 | 1007.36 | 1090.13 | 392.13 |
| C-0440 | 12 | 384 | 576 | 1024 | 2 | 245.62 | 2.06 | 68.00 | 24.09 | 3.58 | 343.36 | 7.46 | 1.89 | 1536.00 | 1041.36 | 1056.13 | 358.13 |
| C-0441 | 12 | 384 | 576 | 4096 | 1 | 245.62 | 8.25 | 34.00 | 96.38 | 3.58 | 387.83 | 6.60 | 1.68 | 1536.00 | 1085.83 | 1011.66 | 313.66 |
| C-0442 | 12 | 384 | 576 | 4096 | 2 | 245.62 | 8.25 | 68.00 | 96.38 | 3.58 | 421.83 | 6.07 | 1.54 | 1536.00 | 1119.83 | 977.66 | 279.66 |
| C-0443 | 12 | 384 | 576 | 8192 | 1 | 245.62 | 16.50 | 34.00 | 192.75 | 3.58 | 492.45 | 5.20 | 1.32 | 1536.00 | 1190.45 | 907.03 | 209.03 |
| C-0444 | 12 | 384 | 576 | 8192 | 2 | 245.62 | 16.50 | 68.00 | 192.75 | 3.58 | 526.45 | 4.86 | 1.23 | 1536.00 | 1224.45 | 873.03 | 175.03 |
| C-0445 | 12 | 512 | 768 | 1024 | 1 | 327.50 | 2.06 | 34.00 | 24.09 | 3.58 | 391.23 | 6.54 | 1.66 | 1536.00 | 1089.23 | 1008.25 | 310.25 |
| C-0446 | 12 | 512 | 768 | 1024 | 2 | 327.50 | 2.06 | 68.00 | 24.09 | 3.58 | 425.23 | 6.02 | 1.53 | 1536.00 | 1123.23 | 974.25 | 276.25 |
| C-0447 | 12 | 512 | 768 | 4096 | 1 | 327.50 | 8.25 | 34.00 | 96.38 | 3.58 | 469.70 | 5.45 | 1.38 | 1536.00 | 1167.70 | 929.78 | 231.78 |
| C-0448 | 12 | 512 | 768 | 4096 | 2 | 327.50 | 8.25 | 68.00 | 96.38 | 3.58 | 503.70 | 5.08 | 1.29 | 1536.00 | 1201.70 | 895.78 | 197.78 |
| C-0449 | 12 | 512 | 768 | 8192 | 1 | 327.50 | 16.50 | 34.00 | 192.75 | 3.58 | 574.33 | 4.46 | 1.13 | 1536.00 | 1272.33 | 825.16 | 127.16 |
| C-0450 | 12 | 512 | 768 | 8192 | 2 | 327.50 | 16.50 | 68.00 | 192.75 | 3.58 | 608.33 | 4.21 | 1.07 | 1536.00 | 1306.33 | 791.16 | 93.16 |
| C-0451 | 16 | 64 | 96 | 1024 | 1 | 41.25 | 1.03 | 34.00 | 32.12 | 3.58 | 111.98 | 22.86 | 5.80 | 2048.00 | 825.98 | 1287.50 | 573.50 |
| C-0452 | 16 | 64 | 96 | 1024 | 2 | 41.25 | 1.03 | 68.00 | 32.12 | 3.58 | 145.98 | 17.54 | 4.45 | 2048.00 | 859.98 | 1253.50 | 539.50 |
| C-0453 | 16 | 64 | 96 | 4096 | 1 | 41.25 | 4.12 | 34.00 | 128.50 | 3.58 | 211.45 | 12.11 | 3.07 | 2048.00 | 925.45 | 1188.03 | 474.03 |
| C-0454 | 16 | 64 | 96 | 4096 | 2 | 41.25 | 4.12 | 68.00 | 128.50 | 3.58 | 245.45 | 10.43 | 2.65 | 2048.00 | 959.45 | 1154.03 | 440.03 |
| C-0455 | 16 | 64 | 96 | 8192 | 1 | 41.25 | 8.25 | 34.00 | 257.00 | 3.58 | 344.08 | 7.44 | 1.89 | 2048.00 | 1058.08 | 1055.41 | 341.41 |
| C-0456 | 16 | 64 | 96 | 8192 | 2 | 41.25 | 8.25 | 68.00 | 257.00 | 3.58 | 378.08 | 6.77 | 1.72 | 2048.00 | 1092.08 | 1021.41 | 307.41 |
| C-0457 | 16 | 128 | 192 | 1024 | 1 | 82.50 | 1.03 | 34.00 | 32.12 | 3.58 | 153.23 | 16.71 | 4.24 | 2048.00 | 867.23 | 1246.25 | 532.25 |
| C-0458 | 16 | 128 | 192 | 1024 | 2 | 82.50 | 1.03 | 68.00 | 32.12 | 3.58 | 187.23 | 13.67 | 3.47 | 2048.00 | 901.23 | 1212.25 | 498.25 |
| C-0459 | 16 | 128 | 192 | 4096 | 1 | 82.50 | 4.12 | 34.00 | 128.50 | 3.58 | 252.70 | 10.13 | 2.57 | 2048.00 | 966.70 | 1146.78 | 432.78 |
| C-0460 | 16 | 128 | 192 | 4096 | 2 | 82.50 | 4.12 | 68.00 | 128.50 | 3.58 | 286.70 | 8.93 | 2.27 | 2048.00 | 1000.70 | 1112.78 | 398.78 |
| C-0461 | 16 | 128 | 192 | 8192 | 1 | 82.50 | 8.25 | 34.00 | 257.00 | 3.58 | 385.33 | 6.64 | 1.69 | 2048.00 | 1099.33 | 1014.16 | 300.16 |
| C-0462 | 16 | 128 | 192 | 8192 | 2 | 82.50 | 8.25 | 68.00 | 257.00 | 3.58 | 419.33 | 6.11 | 1.55 | 2048.00 | 1133.33 | 980.16 | 266.16 |
| C-0463 | 16 | 256 | 384 | 1024 | 1 | 165.00 | 1.03 | 34.00 | 32.12 | 3.58 | 235.73 | 10.86 | 2.76 | 2048.00 | 949.73 | 1163.75 | 449.75 |
| C-0464 | 16 | 256 | 384 | 1024 | 2 | 165.00 | 1.03 | 68.00 | 32.12 | 3.58 | 269.73 | 9.49 | 2.41 | 2048.00 | 983.73 | 1129.75 | 415.75 |
| C-0465 | 16 | 256 | 384 | 4096 | 1 | 165.00 | 4.12 | 34.00 | 128.50 | 3.58 | 335.20 | 7.64 | 1.94 | 2048.00 | 1049.20 | 1064.28 | 350.28 |
| C-0466 | 16 | 256 | 384 | 4096 | 2 | 165.00 | 4.12 | 68.00 | 128.50 | 3.58 | 369.20 | 6.93 | 1.76 | 2048.00 | 1083.20 | 1030.28 | 316.28 |
| C-0467 | 16 | 256 | 384 | 8192 | 1 | 165.00 | 8.25 | 34.00 | 257.00 | 3.58 | 467.83 | 5.47 | 1.39 | 2048.00 | 1181.83 | 931.66 | 217.66 |
| C-0468 | 16 | 256 | 384 | 8192 | 2 | 165.00 | 8.25 | 68.00 | 257.00 | 3.58 | 501.83 | 5.10 | 1.30 | 2048.00 | 1215.83 | 897.66 | 183.66 |
| C-0469 | 16 | 384 | 576 | 1024 | 1 | 247.50 | 1.03 | 34.00 | 32.12 | 3.58 | 318.23 | 8.04 | 2.04 | 2048.00 | 1032.23 | 1081.25 | 367.25 |
| C-0470 | 16 | 384 | 576 | 1024 | 2 | 247.50 | 1.03 | 68.00 | 32.12 | 3.58 | 352.23 | 7.27 | 1.85 | 2048.00 | 1066.23 | 1047.25 | 333.25 |
| C-0471 | 16 | 384 | 576 | 4096 | 1 | 247.50 | 4.12 | 34.00 | 128.50 | 3.58 | 417.70 | 6.13 | 1.56 | 2048.00 | 1131.70 | 981.78 | 267.78 |
| C-0472 | 16 | 384 | 576 | 4096 | 2 | 247.50 | 4.12 | 68.00 | 128.50 | 3.58 | 451.70 | 5.67 | 1.44 | 2048.00 | 1165.70 | 947.78 | 233.78 |
| C-0473 | 16 | 384 | 576 | 8192 | 1 | 247.50 | 8.25 | 34.00 | 257.00 | 3.58 | 550.33 | 4.65 | 1.18 | 2048.00 | 1264.33 | 849.16 | 135.16 |
| C-0474 | 16 | 384 | 576 | 8192 | 2 | 247.50 | 8.25 | 68.00 | 257.00 | 3.58 | 584.33 | 4.38 | 1.11 | 2048.00 | 1298.33 | 815.16 | 101.16 |
| C-0475 | 16 | 512 | 768 | 1024 | 1 | 330.00 | 1.03 | 34.00 | 32.12 | 3.58 | 400.73 | 6.39 | 1.62 | 2048.00 | 1114.73 | 998.75 | 284.75 |
| C-0476 | 16 | 512 | 768 | 1024 | 2 | 330.00 | 1.03 | 68.00 | 32.12 | 3.58 | 434.73 | 5.89 | 1.50 | 2048.00 | 1148.73 | 964.75 | 250.75 |
| C-0477 | 16 | 512 | 768 | 4096 | 1 | 330.00 | 4.12 | 34.00 | 128.50 | 3.58 | 500.20 | 5.12 | 1.30 | 2048.00 | 1214.20 | 899.28 | 185.28 |
| C-0478 | 16 | 512 | 768 | 4096 | 2 | 330.00 | 4.12 | 68.00 | 128.50 | 3.58 | 534.20 | 4.79 | 1.22 | 2048.00 | 1248.20 | 865.28 | 151.28 |
| C-0479 | 16 | 512 | 768 | 8192 | 1 | 330.00 | 8.25 | 34.00 | 257.00 | 3.58 | 632.83 | 4.05 | 1.03 | 2048.00 | 1346.83 | 766.66 | 52.66 |
| C-0480 | 16 | 512 | 768 | 8192 | 2 | 330.00 | 8.25 | 68.00 | 257.00 | 3.58 | 666.83 | 3.84 | 0.97 | 2048.00 | 1380.83 | 732.66 | 18.66 |

### C.5　封存历史 N=262,144 token
| 场景 | M | rK | rV | κ | anchor | factor MiB | EB MiB | anchor MiB | active×2 MiB | tail+sel MiB | post MiB | FP16比 | SAW比 | host raw MiB | seal情景 MiB | 余量post MiB | 余量seal MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-0481 | 4 | 64 | 96 | 1024 | 1 | 80.31 | 4.12 | 68.00 | 8.03 | 4.58 | 165.05 | 31.02 | 7.88 | 1024.00 | 1481.05 | 1234.44 | -81.56 |
| C-0482 | 4 | 64 | 96 | 1024 | 2 | 80.31 | 4.12 | 136.00 | 8.03 | 4.58 | 233.05 | 21.97 | 5.58 | 1024.00 | 1549.05 | 1166.44 | -149.56 |
| C-0483 | 4 | 64 | 96 | 4096 | 1 | 80.31 | 16.50 | 68.00 | 32.12 | 4.58 | 201.52 | 25.41 | 6.45 | 1024.00 | 1517.52 | 1197.97 | -118.03 |
| C-0484 | 4 | 64 | 96 | 4096 | 2 | 80.31 | 16.50 | 136.00 | 32.12 | 4.58 | 269.52 | 19.00 | 4.82 | 1024.00 | 1585.52 | 1129.97 | -186.03 |
| C-0485 | 4 | 64 | 96 | 8192 | 1 | 80.31 | 33.00 | 68.00 | 64.25 | 4.58 | 250.14 | 20.47 | 5.20 | 1024.00 | 1566.14 | 1149.34 | -166.66 |
| C-0486 | 4 | 64 | 96 | 8192 | 2 | 80.31 | 33.00 | 136.00 | 64.25 | 4.58 | 318.14 | 16.09 | 4.09 | 1024.00 | 1634.14 | 1081.34 | -234.66 |
| C-0487 | 4 | 128 | 192 | 1024 | 1 | 160.62 | 4.12 | 68.00 | 8.03 | 4.58 | 245.36 | 20.87 | 5.30 | 1024.00 | 1561.36 | 1154.13 | -161.87 |
| C-0488 | 4 | 128 | 192 | 1024 | 2 | 160.62 | 4.12 | 136.00 | 8.03 | 4.58 | 313.36 | 16.34 | 4.15 | 1024.00 | 1629.36 | 1086.13 | -229.87 |
| C-0489 | 4 | 128 | 192 | 4096 | 1 | 160.62 | 16.50 | 68.00 | 32.12 | 4.58 | 281.83 | 18.17 | 4.61 | 1024.00 | 1597.83 | 1117.66 | -198.34 |
| C-0490 | 4 | 128 | 192 | 4096 | 2 | 160.62 | 16.50 | 136.00 | 32.12 | 4.58 | 349.83 | 14.64 | 3.72 | 1024.00 | 1665.83 | 1049.66 | -266.34 |
| C-0491 | 4 | 128 | 192 | 8192 | 1 | 160.62 | 33.00 | 68.00 | 64.25 | 4.58 | 330.45 | 15.49 | 3.93 | 1024.00 | 1646.45 | 1069.03 | -246.97 |
| C-0492 | 4 | 128 | 192 | 8192 | 2 | 160.62 | 33.00 | 136.00 | 64.25 | 4.58 | 398.45 | 12.85 | 3.26 | 1024.00 | 1714.45 | 1001.03 | -314.97 |
| C-0493 | 4 | 256 | 384 | 1024 | 1 | 321.25 | 4.12 | 68.00 | 8.03 | 4.58 | 405.98 | 12.61 | 3.20 | 1024.00 | 1721.98 | 993.50 | -322.50 |
| C-0494 | 4 | 256 | 384 | 1024 | 2 | 321.25 | 4.12 | 136.00 | 8.03 | 4.58 | 473.98 | 10.80 | 2.74 | 1024.00 | 1789.98 | 925.50 | -390.50 |
| C-0495 | 4 | 256 | 384 | 4096 | 1 | 321.25 | 16.50 | 68.00 | 32.12 | 4.58 | 442.45 | 11.57 | 2.94 | 1024.00 | 1758.45 | 957.03 | -358.97 |
| C-0496 | 4 | 256 | 384 | 4096 | 2 | 321.25 | 16.50 | 136.00 | 32.12 | 4.58 | 510.45 | 10.03 | 2.55 | 1024.00 | 1826.45 | 889.03 | -426.97 |
| C-0497 | 4 | 256 | 384 | 8192 | 1 | 321.25 | 33.00 | 68.00 | 64.25 | 4.58 | 491.08 | 10.43 | 2.65 | 1024.00 | 1807.08 | 908.41 | -407.59 |
| C-0498 | 4 | 256 | 384 | 8192 | 2 | 321.25 | 33.00 | 136.00 | 64.25 | 4.58 | 559.08 | 9.16 | 2.33 | 1024.00 | 1875.08 | 840.41 | -475.59 |
| C-0499 | 4 | 384 | 576 | 1024 | 1 | 481.88 | 4.12 | 68.00 | 8.03 | 4.58 | 566.61 | 9.04 | 2.29 | 1024.00 | 1882.61 | 832.88 | -483.12 |
| C-0500 | 4 | 384 | 576 | 1024 | 2 | 481.88 | 4.12 | 136.00 | 8.03 | 4.58 | 634.61 | 8.07 | 2.05 | 1024.00 | 1950.61 | 764.88 | -551.12 |
| C-0501 | 4 | 384 | 576 | 4096 | 1 | 481.88 | 16.50 | 68.00 | 32.12 | 4.58 | 603.08 | 8.49 | 2.16 | 1024.00 | 1919.08 | 796.41 | -519.59 |
| C-0502 | 4 | 384 | 576 | 4096 | 2 | 481.88 | 16.50 | 136.00 | 32.12 | 4.58 | 671.08 | 7.63 | 1.94 | 1024.00 | 1987.08 | 728.41 | -587.59 |
| C-0503 | 4 | 384 | 576 | 8192 | 1 | 481.88 | 33.00 | 68.00 | 64.25 | 4.58 | 651.70 | 7.86 | 1.99 | 1024.00 | 1967.70 | 747.78 | -568.22 |
| C-0504 | 4 | 384 | 576 | 8192 | 2 | 481.88 | 33.00 | 136.00 | 64.25 | 4.58 | 719.70 | 7.11 | 1.81 | 1024.00 | 2035.70 | 679.78 | -636.22 |
| C-0505 | 4 | 512 | 768 | 1024 | 1 | 642.50 | 4.12 | 68.00 | 8.03 | 4.58 | 727.23 | 7.04 | 1.79 | 1024.00 | 2043.23 | 672.25 | -643.75 |
| C-0506 | 4 | 512 | 768 | 1024 | 2 | 642.50 | 4.12 | 136.00 | 8.03 | 4.58 | 795.23 | 6.44 | 1.63 | 1024.00 | 2111.23 | 604.25 | -711.75 |
| C-0507 | 4 | 512 | 768 | 4096 | 1 | 642.50 | 16.50 | 68.00 | 32.12 | 4.58 | 763.70 | 6.70 | 1.70 | 1024.00 | 2079.70 | 635.78 | -680.22 |
| C-0508 | 4 | 512 | 768 | 4096 | 2 | 642.50 | 16.50 | 136.00 | 32.12 | 4.58 | 831.70 | 6.16 | 1.56 | 1024.00 | 2147.70 | 567.78 | -748.22 |
| C-0509 | 4 | 512 | 768 | 8192 | 1 | 642.50 | 33.00 | 68.00 | 64.25 | 4.58 | 812.33 | 6.30 | 1.60 | 1024.00 | 2128.33 | 587.16 | -728.84 |
| C-0510 | 4 | 512 | 768 | 8192 | 2 | 642.50 | 33.00 | 136.00 | 64.25 | 4.58 | 880.33 | 5.82 | 1.48 | 1024.00 | 2196.33 | 519.16 | -796.84 |
| C-0511 | 8 | 64 | 96 | 1024 | 1 | 80.62 | 3.09 | 68.00 | 16.06 | 4.58 | 172.36 | 29.71 | 7.54 | 2048.00 | 1504.36 | 1227.13 | -104.87 |
| C-0512 | 8 | 64 | 96 | 1024 | 2 | 80.62 | 3.09 | 136.00 | 16.06 | 4.58 | 240.36 | 21.30 | 5.41 | 2048.00 | 1572.36 | 1159.13 | -172.87 |
| C-0513 | 8 | 64 | 96 | 4096 | 1 | 80.62 | 12.38 | 68.00 | 64.25 | 4.58 | 229.83 | 22.28 | 5.66 | 2048.00 | 1561.83 | 1169.66 | -162.34 |
| C-0514 | 8 | 64 | 96 | 4096 | 2 | 80.62 | 12.38 | 136.00 | 64.25 | 4.58 | 297.83 | 17.19 | 4.36 | 2048.00 | 1629.83 | 1101.66 | -230.34 |
| C-0515 | 8 | 64 | 96 | 8192 | 1 | 80.62 | 24.75 | 68.00 | 128.50 | 4.58 | 306.45 | 16.71 | 4.24 | 2048.00 | 1638.45 | 1093.03 | -238.97 |
| C-0516 | 8 | 64 | 96 | 8192 | 2 | 80.62 | 24.75 | 136.00 | 128.50 | 4.58 | 374.45 | 13.67 | 3.47 | 2048.00 | 1706.45 | 1025.03 | -306.97 |
| C-0517 | 8 | 128 | 192 | 1024 | 1 | 161.25 | 3.09 | 68.00 | 16.06 | 4.58 | 252.98 | 20.24 | 5.14 | 2048.00 | 1584.98 | 1146.50 | -185.50 |
| C-0518 | 8 | 128 | 192 | 1024 | 2 | 161.25 | 3.09 | 136.00 | 16.06 | 4.58 | 320.98 | 15.95 | 4.05 | 2048.00 | 1652.98 | 1078.50 | -253.50 |
| C-0519 | 8 | 128 | 192 | 4096 | 1 | 161.25 | 12.38 | 68.00 | 64.25 | 4.58 | 310.45 | 16.49 | 4.19 | 2048.00 | 1642.45 | 1089.03 | -242.97 |
| C-0520 | 8 | 128 | 192 | 4096 | 2 | 161.25 | 12.38 | 136.00 | 64.25 | 4.58 | 378.45 | 13.53 | 3.44 | 2048.00 | 1710.45 | 1021.03 | -310.97 |
| C-0521 | 8 | 128 | 192 | 8192 | 1 | 161.25 | 24.75 | 68.00 | 128.50 | 4.58 | 387.08 | 13.23 | 3.36 | 2048.00 | 1719.08 | 1012.41 | -319.59 |
| C-0522 | 8 | 128 | 192 | 8192 | 2 | 161.25 | 24.75 | 136.00 | 128.50 | 4.58 | 455.08 | 11.25 | 2.86 | 2048.00 | 1787.08 | 944.41 | -387.59 |
| C-0523 | 8 | 256 | 384 | 1024 | 1 | 322.50 | 3.09 | 68.00 | 16.06 | 4.58 | 414.23 | 12.36 | 3.14 | 2048.00 | 1746.23 | 985.25 | -346.75 |
| C-0524 | 8 | 256 | 384 | 1024 | 2 | 322.50 | 3.09 | 136.00 | 16.06 | 4.58 | 482.23 | 10.62 | 2.70 | 2048.00 | 1814.23 | 917.25 | -414.75 |
| C-0525 | 8 | 256 | 384 | 4096 | 1 | 322.50 | 12.38 | 68.00 | 64.25 | 4.58 | 471.70 | 10.85 | 2.76 | 2048.00 | 1803.70 | 927.78 | -404.22 |
| C-0526 | 8 | 256 | 384 | 4096 | 2 | 322.50 | 12.38 | 136.00 | 64.25 | 4.58 | 539.70 | 9.49 | 2.41 | 2048.00 | 1871.70 | 859.78 | -472.22 |
| C-0527 | 8 | 256 | 384 | 8192 | 1 | 322.50 | 24.75 | 68.00 | 128.50 | 4.58 | 548.33 | 9.34 | 2.37 | 2048.00 | 1880.33 | 851.16 | -480.84 |
| C-0528 | 8 | 256 | 384 | 8192 | 2 | 322.50 | 24.75 | 136.00 | 128.50 | 4.58 | 616.33 | 8.31 | 2.11 | 2048.00 | 1948.33 | 783.16 | -548.84 |
| C-0529 | 8 | 384 | 576 | 1024 | 1 | 483.75 | 3.09 | 68.00 | 16.06 | 4.58 | 575.48 | 8.90 | 2.26 | 2048.00 | 1907.48 | 824.00 | -508.00 |
| C-0530 | 8 | 384 | 576 | 1024 | 2 | 483.75 | 3.09 | 136.00 | 16.06 | 4.58 | 643.48 | 7.96 | 2.02 | 2048.00 | 1975.48 | 756.00 | -576.00 |
| C-0531 | 8 | 384 | 576 | 4096 | 1 | 483.75 | 12.38 | 68.00 | 64.25 | 4.58 | 632.95 | 8.09 | 2.05 | 2048.00 | 1964.95 | 766.53 | -565.47 |
| C-0532 | 8 | 384 | 576 | 4096 | 2 | 483.75 | 12.38 | 136.00 | 64.25 | 4.58 | 700.95 | 7.30 | 1.85 | 2048.00 | 2032.95 | 698.53 | -633.47 |
| C-0533 | 8 | 384 | 576 | 8192 | 1 | 483.75 | 24.75 | 68.00 | 128.50 | 4.58 | 709.58 | 7.22 | 1.83 | 2048.00 | 2041.58 | 689.91 | -642.09 |
| C-0534 | 8 | 384 | 576 | 8192 | 2 | 483.75 | 24.75 | 136.00 | 128.50 | 4.58 | 777.58 | 6.58 | 1.67 | 2048.00 | 2109.58 | 621.91 | -710.09 |
| C-0535 | 8 | 512 | 768 | 1024 | 1 | 645.00 | 3.09 | 68.00 | 16.06 | 4.58 | 736.73 | 6.95 | 1.76 | 2048.00 | 2068.73 | 662.75 | -669.25 |
| C-0536 | 8 | 512 | 768 | 1024 | 2 | 645.00 | 3.09 | 136.00 | 16.06 | 4.58 | 804.73 | 6.36 | 1.62 | 2048.00 | 2136.73 | 594.75 | -737.25 |
| C-0537 | 8 | 512 | 768 | 4096 | 1 | 645.00 | 12.38 | 68.00 | 64.25 | 4.58 | 794.20 | 6.45 | 1.64 | 2048.00 | 2126.20 | 605.28 | -726.72 |
| C-0538 | 8 | 512 | 768 | 4096 | 2 | 645.00 | 12.38 | 136.00 | 64.25 | 4.58 | 862.20 | 5.94 | 1.51 | 2048.00 | 2194.20 | 537.28 | -794.72 |
| C-0539 | 8 | 512 | 768 | 8192 | 1 | 645.00 | 24.75 | 68.00 | 128.50 | 4.58 | 870.83 | 5.88 | 1.49 | 2048.00 | 2202.83 | 528.66 | -803.34 |
| C-0540 | 8 | 512 | 768 | 8192 | 2 | 645.00 | 24.75 | 136.00 | 128.50 | 4.58 | 938.83 | 5.45 | 1.38 | 2048.00 | 2270.83 | 460.66 | -871.34 |
| C-0541 | 12 | 64 | 96 | 1024 | 1 | 80.94 | 2.06 | 68.00 | 24.09 | 4.58 | 179.67 | 28.50 | 7.24 | 3072.00 | 1527.67 | 1219.81 | -128.19 |
| C-0542 | 12 | 64 | 96 | 1024 | 2 | 80.94 | 2.06 | 136.00 | 24.09 | 4.58 | 247.67 | 20.67 | 5.25 | 3072.00 | 1595.67 | 1151.81 | -196.19 |
| C-0543 | 12 | 64 | 96 | 4096 | 1 | 80.94 | 8.25 | 68.00 | 96.38 | 4.58 | 258.14 | 19.83 | 5.04 | 3072.00 | 1606.14 | 1141.34 | -206.66 |
| C-0544 | 12 | 64 | 96 | 4096 | 2 | 80.94 | 8.25 | 136.00 | 96.38 | 4.58 | 326.14 | 15.70 | 3.99 | 3072.00 | 1674.14 | 1073.34 | -274.66 |
| C-0545 | 12 | 64 | 96 | 8192 | 1 | 80.94 | 16.50 | 68.00 | 192.75 | 4.58 | 362.77 | 14.11 | 3.58 | 3072.00 | 1710.77 | 1036.72 | -311.28 |
| C-0546 | 12 | 64 | 96 | 8192 | 2 | 80.94 | 16.50 | 136.00 | 192.75 | 4.58 | 430.77 | 11.89 | 3.02 | 3072.00 | 1778.77 | 968.72 | -379.28 |
| C-0547 | 12 | 128 | 192 | 1024 | 1 | 161.88 | 2.06 | 68.00 | 24.09 | 4.58 | 260.61 | 19.65 | 4.99 | 3072.00 | 1608.61 | 1138.88 | -209.12 |
| C-0548 | 12 | 128 | 192 | 1024 | 2 | 161.88 | 2.06 | 136.00 | 24.09 | 4.58 | 328.61 | 15.58 | 3.96 | 3072.00 | 1676.61 | 1070.88 | -277.12 |
| C-0549 | 12 | 128 | 192 | 4096 | 1 | 161.88 | 8.25 | 68.00 | 96.38 | 4.58 | 339.08 | 15.10 | 3.83 | 3072.00 | 1687.08 | 1060.41 | -287.59 |
| C-0550 | 12 | 128 | 192 | 4096 | 2 | 161.88 | 8.25 | 136.00 | 96.38 | 4.58 | 407.08 | 12.58 | 3.19 | 3072.00 | 1755.08 | 992.41 | -355.59 |
| C-0551 | 12 | 128 | 192 | 8192 | 1 | 161.88 | 16.50 | 68.00 | 192.75 | 4.58 | 443.70 | 11.54 | 2.93 | 3072.00 | 1791.70 | 955.78 | -392.22 |
| C-0552 | 12 | 128 | 192 | 8192 | 2 | 161.88 | 16.50 | 136.00 | 192.75 | 4.58 | 511.70 | 10.01 | 2.54 | 3072.00 | 1859.70 | 887.78 | -460.22 |
| C-0553 | 12 | 256 | 384 | 1024 | 1 | 323.75 | 2.06 | 68.00 | 24.09 | 4.58 | 422.48 | 12.12 | 3.08 | 3072.00 | 1770.48 | 977.00 | -371.00 |
| C-0554 | 12 | 256 | 384 | 1024 | 2 | 323.75 | 2.06 | 136.00 | 24.09 | 4.58 | 490.48 | 10.44 | 2.65 | 3072.00 | 1838.48 | 909.00 | -439.00 |
| C-0555 | 12 | 256 | 384 | 4096 | 1 | 323.75 | 8.25 | 68.00 | 96.38 | 4.58 | 500.95 | 10.22 | 2.60 | 3072.00 | 1848.95 | 898.53 | -449.47 |
| C-0556 | 12 | 256 | 384 | 4096 | 2 | 323.75 | 8.25 | 136.00 | 96.38 | 4.58 | 568.95 | 9.00 | 2.28 | 3072.00 | 1916.95 | 830.53 | -517.47 |
| C-0557 | 12 | 256 | 384 | 8192 | 1 | 323.75 | 16.50 | 68.00 | 192.75 | 4.58 | 605.58 | 8.45 | 2.15 | 3072.00 | 1953.58 | 793.91 | -554.09 |
| C-0558 | 12 | 256 | 384 | 8192 | 2 | 323.75 | 16.50 | 136.00 | 192.75 | 4.58 | 673.58 | 7.60 | 1.93 | 3072.00 | 2021.58 | 725.91 | -622.09 |
| C-0559 | 12 | 384 | 576 | 1024 | 1 | 485.62 | 2.06 | 68.00 | 24.09 | 4.58 | 584.36 | 8.76 | 2.22 | 3072.00 | 1932.36 | 815.13 | -532.87 |
| C-0560 | 12 | 384 | 576 | 1024 | 2 | 485.62 | 2.06 | 136.00 | 24.09 | 4.58 | 652.36 | 7.85 | 1.99 | 3072.00 | 2000.36 | 747.13 | -600.87 |
| C-0561 | 12 | 384 | 576 | 4096 | 1 | 485.62 | 8.25 | 68.00 | 96.38 | 4.58 | 662.83 | 7.72 | 1.96 | 3072.00 | 2010.83 | 736.66 | -611.34 |
| C-0562 | 12 | 384 | 576 | 4096 | 2 | 485.62 | 8.25 | 136.00 | 96.38 | 4.58 | 730.83 | 7.01 | 1.78 | 3072.00 | 2078.83 | 668.66 | -679.34 |
| C-0563 | 12 | 384 | 576 | 8192 | 1 | 485.62 | 16.50 | 68.00 | 192.75 | 4.58 | 767.45 | 6.67 | 1.69 | 3072.00 | 2115.45 | 632.03 | -715.97 |
| C-0564 | 12 | 384 | 576 | 8192 | 2 | 485.62 | 16.50 | 136.00 | 192.75 | 4.58 | 835.45 | 6.13 | 1.56 | 3072.00 | 2183.45 | 564.03 | -783.97 |
| C-0565 | 12 | 512 | 768 | 1024 | 1 | 647.50 | 2.06 | 68.00 | 24.09 | 4.58 | 746.23 | 6.86 | 1.74 | 3072.00 | 2094.23 | 653.25 | -694.75 |
| C-0566 | 12 | 512 | 768 | 1024 | 2 | 647.50 | 2.06 | 136.00 | 24.09 | 4.58 | 814.23 | 6.29 | 1.60 | 3072.00 | 2162.23 | 585.25 | -762.75 |
| C-0567 | 12 | 512 | 768 | 4096 | 1 | 647.50 | 8.25 | 68.00 | 96.38 | 4.58 | 824.70 | 6.21 | 1.58 | 3072.00 | 2172.70 | 574.78 | -773.22 |
| C-0568 | 12 | 512 | 768 | 4096 | 2 | 647.50 | 8.25 | 136.00 | 96.38 | 4.58 | 892.70 | 5.74 | 1.46 | 3072.00 | 2240.70 | 506.78 | -841.22 |
| C-0569 | 12 | 512 | 768 | 8192 | 1 | 647.50 | 16.50 | 68.00 | 192.75 | 4.58 | 929.33 | 5.51 | 1.40 | 3072.00 | 2277.33 | 470.16 | -877.84 |
| C-0570 | 12 | 512 | 768 | 8192 | 2 | 647.50 | 16.50 | 136.00 | 192.75 | 4.58 | 997.33 | 5.13 | 1.30 | 3072.00 | 2345.33 | 402.16 | -945.84 |
| C-0571 | 16 | 64 | 96 | 1024 | 1 | 81.25 | 1.03 | 68.00 | 32.12 | 4.58 | 186.98 | 27.38 | 6.95 | 4096.00 | 1550.98 | 1212.50 | -151.50 |
| C-0572 | 16 | 64 | 96 | 1024 | 2 | 81.25 | 1.03 | 136.00 | 32.12 | 4.58 | 254.98 | 20.08 | 5.10 | 4096.00 | 1618.98 | 1144.50 | -219.50 |
| C-0573 | 16 | 64 | 96 | 4096 | 1 | 81.25 | 4.12 | 68.00 | 128.50 | 4.58 | 286.45 | 17.87 | 4.54 | 4096.00 | 1650.45 | 1113.03 | -250.97 |
| C-0574 | 16 | 64 | 96 | 4096 | 2 | 81.25 | 4.12 | 136.00 | 128.50 | 4.58 | 354.45 | 14.44 | 3.67 | 4096.00 | 1718.45 | 1045.03 | -318.97 |
| C-0575 | 16 | 64 | 96 | 8192 | 1 | 81.25 | 8.25 | 68.00 | 257.00 | 4.58 | 419.08 | 12.22 | 3.10 | 4096.00 | 1783.08 | 980.41 | -383.59 |
| C-0576 | 16 | 64 | 96 | 8192 | 2 | 81.25 | 8.25 | 136.00 | 257.00 | 4.58 | 487.08 | 10.51 | 2.67 | 4096.00 | 1851.08 | 912.41 | -451.59 |
| C-0577 | 16 | 128 | 192 | 1024 | 1 | 162.50 | 1.03 | 68.00 | 32.12 | 4.58 | 268.23 | 19.09 | 4.85 | 4096.00 | 1632.23 | 1131.25 | -232.75 |
| C-0578 | 16 | 128 | 192 | 1024 | 2 | 162.50 | 1.03 | 136.00 | 32.12 | 4.58 | 336.23 | 15.23 | 3.87 | 4096.00 | 1700.23 | 1063.25 | -300.75 |
| C-0579 | 16 | 128 | 192 | 4096 | 1 | 162.50 | 4.12 | 68.00 | 128.50 | 4.58 | 367.70 | 13.92 | 3.54 | 4096.00 | 1731.70 | 1031.78 | -332.22 |
| C-0580 | 16 | 128 | 192 | 4096 | 2 | 162.50 | 4.12 | 136.00 | 128.50 | 4.58 | 435.70 | 11.75 | 2.98 | 4096.00 | 1799.70 | 963.78 | -400.22 |
| C-0581 | 16 | 128 | 192 | 8192 | 1 | 162.50 | 8.25 | 68.00 | 257.00 | 4.58 | 500.33 | 10.23 | 2.60 | 4096.00 | 1864.33 | 899.16 | -464.84 |
| C-0582 | 16 | 128 | 192 | 8192 | 2 | 162.50 | 8.25 | 136.00 | 257.00 | 4.58 | 568.33 | 9.01 | 2.29 | 4096.00 | 1932.33 | 831.16 | -532.84 |
| C-0583 | 16 | 256 | 384 | 1024 | 1 | 325.00 | 1.03 | 68.00 | 32.12 | 4.58 | 430.73 | 11.89 | 3.02 | 4096.00 | 1794.73 | 968.75 | -395.25 |
| C-0584 | 16 | 256 | 384 | 1024 | 2 | 325.00 | 1.03 | 136.00 | 32.12 | 4.58 | 498.73 | 10.27 | 2.61 | 4096.00 | 1862.73 | 900.75 | -463.25 |
| C-0585 | 16 | 256 | 384 | 4096 | 1 | 325.00 | 4.12 | 68.00 | 128.50 | 4.58 | 530.20 | 9.66 | 2.45 | 4096.00 | 1894.20 | 869.28 | -494.72 |
| C-0586 | 16 | 256 | 384 | 4096 | 2 | 325.00 | 4.12 | 136.00 | 128.50 | 4.58 | 598.20 | 8.56 | 2.17 | 4096.00 | 1962.20 | 801.28 | -562.72 |
| C-0587 | 16 | 256 | 384 | 8192 | 1 | 325.00 | 8.25 | 68.00 | 257.00 | 4.58 | 662.83 | 7.72 | 1.96 | 4096.00 | 2026.83 | 736.66 | -627.34 |
| C-0588 | 16 | 256 | 384 | 8192 | 2 | 325.00 | 8.25 | 136.00 | 257.00 | 4.58 | 730.83 | 7.01 | 1.78 | 4096.00 | 2094.83 | 668.66 | -695.34 |
| C-0589 | 16 | 384 | 576 | 1024 | 1 | 487.50 | 1.03 | 68.00 | 32.12 | 4.58 | 593.23 | 8.63 | 2.19 | 4096.00 | 1957.23 | 806.25 | -557.75 |
| C-0590 | 16 | 384 | 576 | 1024 | 2 | 487.50 | 1.03 | 136.00 | 32.12 | 4.58 | 661.23 | 7.74 | 1.97 | 4096.00 | 2025.23 | 738.25 | -625.75 |
| C-0591 | 16 | 384 | 576 | 4096 | 1 | 487.50 | 4.12 | 68.00 | 128.50 | 4.58 | 692.70 | 7.39 | 1.88 | 4096.00 | 2056.70 | 706.78 | -657.22 |
| C-0592 | 16 | 384 | 576 | 4096 | 2 | 487.50 | 4.12 | 136.00 | 128.50 | 4.58 | 760.70 | 6.73 | 1.71 | 4096.00 | 2124.70 | 638.78 | -725.22 |
| C-0593 | 16 | 384 | 576 | 8192 | 1 | 487.50 | 8.25 | 68.00 | 257.00 | 4.58 | 825.33 | 6.20 | 1.58 | 4096.00 | 2189.33 | 574.16 | -789.84 |
| C-0594 | 16 | 384 | 576 | 8192 | 2 | 487.50 | 8.25 | 136.00 | 257.00 | 4.58 | 893.33 | 5.73 | 1.46 | 4096.00 | 2257.33 | 506.16 | -857.84 |
| C-0595 | 16 | 512 | 768 | 1024 | 1 | 650.00 | 1.03 | 68.00 | 32.12 | 4.58 | 755.73 | 6.77 | 1.72 | 4096.00 | 2119.73 | 643.75 | -720.25 |
| C-0596 | 16 | 512 | 768 | 1024 | 2 | 650.00 | 1.03 | 136.00 | 32.12 | 4.58 | 823.73 | 6.22 | 1.58 | 4096.00 | 2187.73 | 575.75 | -788.25 |
| C-0597 | 16 | 512 | 768 | 4096 | 1 | 650.00 | 4.12 | 68.00 | 128.50 | 4.58 | 855.20 | 5.99 | 1.52 | 4096.00 | 2219.20 | 544.28 | -819.72 |
| C-0598 | 16 | 512 | 768 | 4096 | 2 | 650.00 | 4.12 | 136.00 | 128.50 | 4.58 | 923.20 | 5.55 | 1.41 | 4096.00 | 2287.20 | 476.28 | -887.72 |
| C-0599 | 16 | 512 | 768 | 8192 | 1 | 650.00 | 8.25 | 68.00 | 257.00 | 4.58 | 987.83 | 5.18 | 1.32 | 4096.00 | 2351.83 | 411.66 | -952.34 |
| C-0600 | 16 | 512 | 768 | 8192 | 2 | 650.00 | 8.25 | 136.00 | 257.00 | 4.58 | 1055.83 | 4.85 | 1.23 | 4096.00 | 2419.83 | 343.66 | -1020.34 |

### C.6　封存历史 N=393,216 token
| 场景 | M | rK | rV | κ | anchor | factor MiB | EB MiB | anchor MiB | active×2 MiB | tail+sel MiB | post MiB | FP16比 | SAW比 | host raw MiB | seal情景 MiB | 余量post MiB | 余量seal MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-0601 | 4 | 64 | 96 | 1024 | 1 | 120.31 | 4.12 | 102.00 | 8.03 | 5.58 | 240.05 | 31.99 | 8.12 | 1536.00 | 2206.05 | 1159.44 | -806.56 |
| C-0602 | 4 | 64 | 96 | 1024 | 2 | 120.31 | 4.12 | 204.00 | 8.03 | 5.58 | 342.05 | 22.45 | 5.70 | 1536.00 | 2308.05 | 1057.44 | -908.56 |
| C-0603 | 4 | 64 | 96 | 4096 | 1 | 120.31 | 16.50 | 102.00 | 32.12 | 5.58 | 276.52 | 27.77 | 7.05 | 1536.00 | 2242.52 | 1122.97 | -843.03 |
| C-0604 | 4 | 64 | 96 | 4096 | 2 | 120.31 | 16.50 | 204.00 | 32.12 | 5.58 | 378.52 | 20.29 | 5.15 | 1536.00 | 2344.52 | 1020.97 | -945.03 |
| C-0605 | 4 | 64 | 96 | 8192 | 1 | 120.31 | 33.00 | 102.00 | 64.25 | 5.58 | 325.14 | 23.62 | 6.00 | 1536.00 | 2291.14 | 1074.34 | -891.66 |
| C-0606 | 4 | 64 | 96 | 8192 | 2 | 120.31 | 33.00 | 204.00 | 64.25 | 5.58 | 427.14 | 17.98 | 4.57 | 1536.00 | 2393.14 | 972.34 | -993.66 |
| C-0607 | 4 | 128 | 192 | 1024 | 1 | 240.62 | 4.12 | 102.00 | 8.03 | 5.58 | 360.36 | 21.31 | 5.41 | 1536.00 | 2326.36 | 1039.13 | -926.87 |
| C-0608 | 4 | 128 | 192 | 1024 | 2 | 240.62 | 4.12 | 204.00 | 8.03 | 5.58 | 462.36 | 16.61 | 4.22 | 1536.00 | 2428.36 | 937.13 | -1028.87 |
| C-0609 | 4 | 128 | 192 | 4096 | 1 | 240.62 | 16.50 | 102.00 | 32.12 | 5.58 | 396.83 | 19.35 | 4.91 | 1536.00 | 2362.83 | 1002.66 | -963.34 |
| C-0610 | 4 | 128 | 192 | 4096 | 2 | 240.62 | 16.50 | 204.00 | 32.12 | 5.58 | 498.83 | 15.40 | 3.91 | 1536.00 | 2464.83 | 900.66 | -1065.34 |
| C-0611 | 4 | 128 | 192 | 8192 | 1 | 240.62 | 33.00 | 102.00 | 64.25 | 5.58 | 445.45 | 17.24 | 4.38 | 1536.00 | 2411.45 | 954.03 | -1011.97 |
| C-0612 | 4 | 128 | 192 | 8192 | 2 | 240.62 | 33.00 | 204.00 | 64.25 | 5.58 | 547.45 | 14.03 | 3.56 | 1536.00 | 2513.45 | 852.03 | -1113.97 |
| C-0613 | 4 | 256 | 384 | 1024 | 1 | 481.25 | 4.12 | 102.00 | 8.03 | 5.58 | 600.98 | 12.78 | 3.24 | 1536.00 | 2566.98 | 798.50 | -1167.50 |
| C-0614 | 4 | 256 | 384 | 1024 | 2 | 481.25 | 4.12 | 204.00 | 8.03 | 5.58 | 702.98 | 10.92 | 2.77 | 1536.00 | 2668.98 | 696.50 | -1269.50 |
| C-0615 | 4 | 256 | 384 | 4096 | 1 | 481.25 | 16.50 | 102.00 | 32.12 | 5.58 | 637.45 | 12.05 | 3.06 | 1536.00 | 2603.45 | 762.03 | -1203.97 |
| C-0616 | 4 | 256 | 384 | 4096 | 2 | 481.25 | 16.50 | 204.00 | 32.12 | 5.58 | 739.45 | 10.39 | 2.64 | 1536.00 | 2705.45 | 660.03 | -1305.97 |
| C-0617 | 4 | 256 | 384 | 8192 | 1 | 481.25 | 33.00 | 102.00 | 64.25 | 5.58 | 686.08 | 11.19 | 2.84 | 1536.00 | 2652.08 | 713.41 | -1252.59 |
| C-0618 | 4 | 256 | 384 | 8192 | 2 | 481.25 | 33.00 | 204.00 | 64.25 | 5.58 | 788.08 | 9.75 | 2.47 | 1536.00 | 2754.08 | 611.41 | -1354.59 |
| C-0619 | 4 | 384 | 576 | 1024 | 1 | 721.88 | 4.12 | 102.00 | 8.03 | 5.58 | 841.61 | 9.13 | 2.32 | 1536.00 | 2807.61 | 557.88 | -1408.12 |
| C-0620 | 4 | 384 | 576 | 1024 | 2 | 721.88 | 4.12 | 204.00 | 8.03 | 5.58 | 943.61 | 8.14 | 2.07 | 1536.00 | 2909.61 | 455.88 | -1510.12 |
| C-0621 | 4 | 384 | 576 | 4096 | 1 | 721.88 | 16.50 | 102.00 | 32.12 | 5.58 | 878.08 | 8.75 | 2.22 | 1536.00 | 2844.08 | 521.41 | -1444.59 |
| C-0622 | 4 | 384 | 576 | 4096 | 2 | 721.88 | 16.50 | 204.00 | 32.12 | 5.58 | 980.08 | 7.84 | 1.99 | 1536.00 | 2946.08 | 419.41 | -1546.59 |
| C-0623 | 4 | 384 | 576 | 8192 | 1 | 721.88 | 33.00 | 102.00 | 64.25 | 5.58 | 926.70 | 8.29 | 2.10 | 1536.00 | 2892.70 | 472.78 | -1493.22 |
| C-0624 | 4 | 384 | 576 | 8192 | 2 | 721.88 | 33.00 | 204.00 | 64.25 | 5.58 | 1028.70 | 7.47 | 1.90 | 1536.00 | 2994.70 | 370.78 | -1595.22 |
| C-0625 | 4 | 512 | 768 | 1024 | 1 | 962.50 | 4.12 | 102.00 | 8.03 | 5.58 | 1082.23 | 7.10 | 1.80 | 1536.00 | 3048.23 | 317.25 | -1648.75 |
| C-0626 | 4 | 512 | 768 | 1024 | 2 | 962.50 | 4.12 | 204.00 | 8.03 | 5.58 | 1184.23 | 6.49 | 1.65 | 1536.00 | 3150.23 | 215.25 | -1750.75 |
| C-0627 | 4 | 512 | 768 | 4096 | 1 | 962.50 | 16.50 | 102.00 | 32.12 | 5.58 | 1118.70 | 6.87 | 1.74 | 1536.00 | 3084.70 | 280.78 | -1685.22 |
| C-0628 | 4 | 512 | 768 | 4096 | 2 | 962.50 | 16.50 | 204.00 | 32.12 | 5.58 | 1220.70 | 6.29 | 1.60 | 1536.00 | 3186.70 | 178.78 | -1787.22 |
| C-0629 | 4 | 512 | 768 | 8192 | 1 | 962.50 | 33.00 | 102.00 | 64.25 | 5.58 | 1167.33 | 6.58 | 1.67 | 1536.00 | 3133.33 | 232.16 | -1733.84 |
| C-0630 | 4 | 512 | 768 | 8192 | 2 | 962.50 | 33.00 | 204.00 | 64.25 | 5.58 | 1269.33 | 6.05 | 1.54 | 1536.00 | 3235.33 | 130.16 | -1835.84 |
| C-0631 | 8 | 64 | 96 | 1024 | 1 | 120.62 | 3.09 | 102.00 | 16.06 | 5.58 | 247.36 | 31.05 | 7.88 | 3072.00 | 2229.36 | 1152.13 | -829.87 |
| C-0632 | 8 | 64 | 96 | 1024 | 2 | 120.62 | 3.09 | 204.00 | 16.06 | 5.58 | 349.36 | 21.98 | 5.58 | 3072.00 | 2331.36 | 1050.13 | -931.87 |
| C-0633 | 8 | 64 | 96 | 4096 | 1 | 120.62 | 12.38 | 102.00 | 64.25 | 5.58 | 304.83 | 25.19 | 6.40 | 3072.00 | 2286.83 | 1094.66 | -887.34 |
| C-0634 | 8 | 64 | 96 | 4096 | 2 | 120.62 | 12.38 | 204.00 | 64.25 | 5.58 | 406.83 | 18.88 | 4.79 | 3072.00 | 2388.83 | 992.66 | -989.34 |
| C-0635 | 8 | 64 | 96 | 8192 | 1 | 120.62 | 24.75 | 102.00 | 128.50 | 5.58 | 381.45 | 20.13 | 5.11 | 3072.00 | 2363.45 | 1018.03 | -963.97 |
| C-0636 | 8 | 64 | 96 | 8192 | 2 | 120.62 | 24.75 | 204.00 | 128.50 | 5.58 | 483.45 | 15.89 | 4.03 | 3072.00 | 2465.45 | 916.03 | -1065.97 |
| C-0637 | 8 | 128 | 192 | 1024 | 1 | 241.25 | 3.09 | 102.00 | 16.06 | 5.58 | 367.98 | 20.87 | 5.30 | 3072.00 | 2349.98 | 1031.50 | -950.50 |
| C-0638 | 8 | 128 | 192 | 1024 | 2 | 241.25 | 3.09 | 204.00 | 16.06 | 5.58 | 469.98 | 16.34 | 4.15 | 3072.00 | 2451.98 | 929.50 | -1052.50 |
| C-0639 | 8 | 128 | 192 | 4096 | 1 | 241.25 | 12.38 | 102.00 | 64.25 | 5.58 | 425.45 | 18.05 | 4.58 | 3072.00 | 2407.45 | 974.03 | -1007.97 |
| C-0640 | 8 | 128 | 192 | 4096 | 2 | 241.25 | 12.38 | 204.00 | 64.25 | 5.58 | 527.45 | 14.56 | 3.70 | 3072.00 | 2509.45 | 872.03 | -1109.97 |
| C-0641 | 8 | 128 | 192 | 8192 | 1 | 241.25 | 24.75 | 102.00 | 128.50 | 5.58 | 502.08 | 15.30 | 3.88 | 3072.00 | 2484.08 | 897.41 | -1084.59 |
| C-0642 | 8 | 128 | 192 | 8192 | 2 | 241.25 | 24.75 | 204.00 | 128.50 | 5.58 | 604.08 | 12.71 | 3.23 | 3072.00 | 2586.08 | 795.41 | -1186.59 |
| C-0643 | 8 | 256 | 384 | 1024 | 1 | 482.50 | 3.09 | 102.00 | 16.06 | 5.58 | 609.23 | 12.61 | 3.20 | 3072.00 | 2591.23 | 790.25 | -1191.75 |
| C-0644 | 8 | 256 | 384 | 1024 | 2 | 482.50 | 3.09 | 204.00 | 16.06 | 5.58 | 711.23 | 10.80 | 2.74 | 3072.00 | 2693.23 | 688.25 | -1293.75 |
| C-0645 | 8 | 256 | 384 | 4096 | 1 | 482.50 | 12.38 | 102.00 | 64.25 | 5.58 | 666.70 | 11.52 | 2.92 | 3072.00 | 2648.70 | 732.78 | -1249.22 |
| C-0646 | 8 | 256 | 384 | 4096 | 2 | 482.50 | 12.38 | 204.00 | 64.25 | 5.58 | 768.70 | 9.99 | 2.54 | 3072.00 | 2750.70 | 630.78 | -1351.22 |
| C-0647 | 8 | 256 | 384 | 8192 | 1 | 482.50 | 24.75 | 102.00 | 128.50 | 5.58 | 743.33 | 10.33 | 2.62 | 3072.00 | 2725.33 | 656.16 | -1325.84 |
| C-0648 | 8 | 256 | 384 | 8192 | 2 | 482.50 | 24.75 | 204.00 | 128.50 | 5.58 | 845.33 | 9.09 | 2.31 | 3072.00 | 2827.33 | 554.16 | -1427.84 |
| C-0649 | 8 | 384 | 576 | 1024 | 1 | 723.75 | 3.09 | 102.00 | 16.06 | 5.58 | 850.48 | 9.03 | 2.29 | 3072.00 | 2832.48 | 549.00 | -1433.00 |
| C-0650 | 8 | 384 | 576 | 1024 | 2 | 723.75 | 3.09 | 204.00 | 16.06 | 5.58 | 952.48 | 8.06 | 2.05 | 3072.00 | 2934.48 | 447.00 | -1535.00 |
| C-0651 | 8 | 384 | 576 | 4096 | 1 | 723.75 | 12.38 | 102.00 | 64.25 | 5.58 | 907.95 | 8.46 | 2.15 | 3072.00 | 2889.95 | 491.53 | -1490.47 |
| C-0652 | 8 | 384 | 576 | 4096 | 2 | 723.75 | 12.38 | 204.00 | 64.25 | 5.58 | 1009.95 | 7.60 | 1.93 | 3072.00 | 2991.95 | 389.53 | -1592.47 |
| C-0653 | 8 | 384 | 576 | 8192 | 1 | 723.75 | 24.75 | 102.00 | 128.50 | 5.58 | 984.58 | 7.80 | 1.98 | 3072.00 | 2966.58 | 414.91 | -1567.09 |
| C-0654 | 8 | 384 | 576 | 8192 | 2 | 723.75 | 24.75 | 204.00 | 128.50 | 5.58 | 1086.58 | 7.07 | 1.79 | 3072.00 | 3068.58 | 312.91 | -1669.09 |
| C-0655 | 8 | 512 | 768 | 1024 | 1 | 965.00 | 3.09 | 102.00 | 16.06 | 5.58 | 1091.73 | 7.03 | 1.79 | 3072.00 | 3073.73 | 307.75 | -1674.25 |
| C-0656 | 8 | 512 | 768 | 1024 | 2 | 965.00 | 3.09 | 204.00 | 16.06 | 5.58 | 1193.73 | 6.43 | 1.63 | 3072.00 | 3175.73 | 205.75 | -1776.25 |
| C-0657 | 8 | 512 | 768 | 4096 | 1 | 965.00 | 12.38 | 102.00 | 64.25 | 5.58 | 1149.20 | 6.68 | 1.70 | 3072.00 | 3131.20 | 250.28 | -1731.72 |
| C-0658 | 8 | 512 | 768 | 4096 | 2 | 965.00 | 12.38 | 204.00 | 64.25 | 5.58 | 1251.20 | 6.14 | 1.56 | 3072.00 | 3233.20 | 148.28 | -1833.72 |
| C-0659 | 8 | 512 | 768 | 8192 | 1 | 965.00 | 24.75 | 102.00 | 128.50 | 5.58 | 1225.83 | 6.27 | 1.59 | 3072.00 | 3207.83 | 173.66 | -1808.34 |
| C-0660 | 8 | 512 | 768 | 8192 | 2 | 965.00 | 24.75 | 204.00 | 128.50 | 5.58 | 1327.83 | 5.78 | 1.47 | 3072.00 | 3309.83 | 71.66 | -1910.34 |
| C-0661 | 12 | 64 | 96 | 1024 | 1 | 120.94 | 2.06 | 102.00 | 24.09 | 5.58 | 254.67 | 30.16 | 7.66 | 4608.00 | 2252.67 | 1144.81 | -853.19 |
| C-0662 | 12 | 64 | 96 | 1024 | 2 | 120.94 | 2.06 | 204.00 | 24.09 | 5.58 | 356.67 | 21.53 | 5.47 | 4608.00 | 2354.67 | 1042.81 | -955.19 |
| C-0663 | 12 | 64 | 96 | 4096 | 1 | 120.94 | 8.25 | 102.00 | 96.38 | 5.58 | 333.14 | 23.05 | 5.85 | 4608.00 | 2331.14 | 1066.34 | -931.66 |
| C-0664 | 12 | 64 | 96 | 4096 | 2 | 120.94 | 8.25 | 204.00 | 96.38 | 5.58 | 435.14 | 17.65 | 4.48 | 4608.00 | 2433.14 | 964.34 | -1033.66 |
| C-0665 | 12 | 64 | 96 | 8192 | 1 | 120.94 | 16.50 | 102.00 | 192.75 | 5.58 | 437.77 | 17.54 | 4.45 | 4608.00 | 2435.77 | 961.72 | -1036.28 |
| C-0666 | 12 | 64 | 96 | 8192 | 2 | 120.94 | 16.50 | 204.00 | 192.75 | 5.58 | 539.77 | 14.23 | 3.61 | 4608.00 | 2537.77 | 859.72 | -1138.28 |
| C-0667 | 12 | 128 | 192 | 1024 | 1 | 241.88 | 2.06 | 102.00 | 24.09 | 5.58 | 375.61 | 20.45 | 5.19 | 4608.00 | 2373.61 | 1023.88 | -974.12 |
| C-0668 | 12 | 128 | 192 | 1024 | 2 | 241.88 | 2.06 | 204.00 | 24.09 | 5.58 | 477.61 | 16.08 | 4.08 | 4608.00 | 2475.61 | 921.88 | -1076.12 |
| C-0669 | 12 | 128 | 192 | 4096 | 1 | 241.88 | 8.25 | 102.00 | 96.38 | 5.58 | 454.08 | 16.91 | 4.29 | 4608.00 | 2452.08 | 945.41 | -1052.59 |
| C-0670 | 12 | 128 | 192 | 4096 | 2 | 241.88 | 8.25 | 204.00 | 96.38 | 5.58 | 556.08 | 13.81 | 3.51 | 4608.00 | 2554.08 | 843.41 | -1154.59 |
| C-0671 | 12 | 128 | 192 | 8192 | 1 | 241.88 | 16.50 | 102.00 | 192.75 | 5.58 | 558.70 | 13.75 | 3.49 | 4608.00 | 2556.70 | 840.78 | -1157.22 |
| C-0672 | 12 | 128 | 192 | 8192 | 2 | 241.88 | 16.50 | 204.00 | 192.75 | 5.58 | 660.70 | 11.62 | 2.95 | 4608.00 | 2658.70 | 738.78 | -1259.22 |
| C-0673 | 12 | 256 | 384 | 1024 | 1 | 483.75 | 2.06 | 102.00 | 24.09 | 5.58 | 617.48 | 12.44 | 3.16 | 4608.00 | 2615.48 | 782.00 | -1216.00 |
| C-0674 | 12 | 256 | 384 | 1024 | 2 | 483.75 | 2.06 | 204.00 | 24.09 | 5.58 | 719.48 | 10.67 | 2.71 | 4608.00 | 2717.48 | 680.00 | -1318.00 |
| C-0675 | 12 | 256 | 384 | 4096 | 1 | 483.75 | 8.25 | 102.00 | 96.38 | 5.58 | 695.95 | 11.04 | 2.80 | 4608.00 | 2693.95 | 703.53 | -1294.47 |
| C-0676 | 12 | 256 | 384 | 4096 | 2 | 483.75 | 8.25 | 204.00 | 96.38 | 5.58 | 797.95 | 9.62 | 2.44 | 4608.00 | 2795.95 | 601.53 | -1396.47 |
| C-0677 | 12 | 256 | 384 | 8192 | 1 | 483.75 | 16.50 | 102.00 | 192.75 | 5.58 | 800.58 | 9.59 | 2.44 | 4608.00 | 2798.58 | 598.91 | -1399.09 |
| C-0678 | 12 | 256 | 384 | 8192 | 2 | 483.75 | 16.50 | 204.00 | 192.75 | 5.58 | 902.58 | 8.51 | 2.16 | 4608.00 | 2900.58 | 496.91 | -1501.09 |
| C-0679 | 12 | 384 | 576 | 1024 | 1 | 725.62 | 2.06 | 102.00 | 24.09 | 5.58 | 859.36 | 8.94 | 2.27 | 4608.00 | 2857.36 | 540.13 | -1457.87 |
| C-0680 | 12 | 384 | 576 | 1024 | 2 | 725.62 | 2.06 | 204.00 | 24.09 | 5.58 | 961.36 | 7.99 | 2.03 | 4608.00 | 2959.36 | 438.13 | -1559.87 |
| C-0681 | 12 | 384 | 576 | 4096 | 1 | 725.62 | 8.25 | 102.00 | 96.38 | 5.58 | 937.83 | 8.19 | 2.08 | 4608.00 | 2935.83 | 461.66 | -1536.34 |
| C-0682 | 12 | 384 | 576 | 4096 | 2 | 725.62 | 8.25 | 204.00 | 96.38 | 5.58 | 1039.83 | 7.39 | 1.88 | 4608.00 | 3037.83 | 359.66 | -1638.34 |
| C-0683 | 12 | 384 | 576 | 8192 | 1 | 725.62 | 16.50 | 102.00 | 192.75 | 5.58 | 1042.45 | 7.37 | 1.87 | 4608.00 | 3040.45 | 357.03 | -1640.97 |
| C-0684 | 12 | 384 | 576 | 8192 | 2 | 725.62 | 16.50 | 204.00 | 192.75 | 5.58 | 1144.45 | 6.71 | 1.70 | 4608.00 | 3142.45 | 255.03 | -1742.97 |
| C-0685 | 12 | 512 | 768 | 1024 | 1 | 967.50 | 2.06 | 102.00 | 24.09 | 5.58 | 1101.23 | 6.97 | 1.77 | 4608.00 | 3099.23 | 298.25 | -1699.75 |
| C-0686 | 12 | 512 | 768 | 1024 | 2 | 967.50 | 2.06 | 204.00 | 24.09 | 5.58 | 1203.23 | 6.38 | 1.62 | 4608.00 | 3201.23 | 196.25 | -1801.75 |
| C-0687 | 12 | 512 | 768 | 4096 | 1 | 967.50 | 8.25 | 102.00 | 96.38 | 5.58 | 1179.70 | 6.51 | 1.65 | 4608.00 | 3177.70 | 219.78 | -1778.22 |
| C-0688 | 12 | 512 | 768 | 4096 | 2 | 967.50 | 8.25 | 204.00 | 96.38 | 5.58 | 1281.70 | 5.99 | 1.52 | 4608.00 | 3279.70 | 117.78 | -1880.22 |
| C-0689 | 12 | 512 | 768 | 8192 | 1 | 967.50 | 16.50 | 102.00 | 192.75 | 5.58 | 1284.33 | 5.98 | 1.52 | 4608.00 | 3282.33 | 115.16 | -1882.84 |
| C-0690 | 12 | 512 | 768 | 8192 | 2 | 967.50 | 16.50 | 204.00 | 192.75 | 5.58 | 1386.33 | 5.54 | 1.41 | 4608.00 | 3384.33 | 13.16 | -1984.84 |
| C-0691 | 16 | 64 | 96 | 1024 | 1 | 121.25 | 1.03 | 102.00 | 32.12 | 5.58 | 261.98 | 29.31 | 7.44 | 6144.00 | 2275.98 | 1137.50 | -876.50 |
| C-0692 | 16 | 64 | 96 | 1024 | 2 | 121.25 | 1.03 | 204.00 | 32.12 | 5.58 | 363.98 | 21.10 | 5.36 | 6144.00 | 2377.98 | 1035.50 | -978.50 |
| C-0693 | 16 | 64 | 96 | 4096 | 1 | 121.25 | 4.12 | 102.00 | 128.50 | 5.58 | 361.45 | 21.25 | 5.39 | 6144.00 | 2375.45 | 1038.03 | -975.97 |
| C-0694 | 16 | 64 | 96 | 4096 | 2 | 121.25 | 4.12 | 204.00 | 128.50 | 5.58 | 463.45 | 16.57 | 4.21 | 6144.00 | 2477.45 | 936.03 | -1077.97 |
| C-0695 | 16 | 64 | 96 | 8192 | 1 | 121.25 | 8.25 | 102.00 | 257.00 | 5.58 | 494.08 | 15.54 | 3.95 | 6144.00 | 2508.08 | 905.41 | -1108.59 |
| C-0696 | 16 | 64 | 96 | 8192 | 2 | 121.25 | 8.25 | 204.00 | 257.00 | 5.58 | 596.08 | 12.88 | 3.27 | 6144.00 | 2610.08 | 803.41 | -1210.59 |
| C-0697 | 16 | 128 | 192 | 1024 | 1 | 242.50 | 1.03 | 102.00 | 32.12 | 5.58 | 383.23 | 20.04 | 5.09 | 6144.00 | 2397.23 | 1016.25 | -997.75 |
| C-0698 | 16 | 128 | 192 | 1024 | 2 | 242.50 | 1.03 | 204.00 | 32.12 | 5.58 | 485.23 | 15.83 | 4.02 | 6144.00 | 2499.23 | 914.25 | -1099.75 |
| C-0699 | 16 | 128 | 192 | 4096 | 1 | 242.50 | 4.12 | 102.00 | 128.50 | 5.58 | 482.70 | 15.91 | 4.04 | 6144.00 | 2496.70 | 916.78 | -1097.22 |
| C-0700 | 16 | 128 | 192 | 4096 | 2 | 242.50 | 4.12 | 204.00 | 128.50 | 5.58 | 584.70 | 13.13 | 3.34 | 6144.00 | 2598.70 | 814.78 | -1199.22 |
| C-0701 | 16 | 128 | 192 | 8192 | 1 | 242.50 | 8.25 | 102.00 | 257.00 | 5.58 | 615.33 | 12.48 | 3.17 | 6144.00 | 2629.33 | 784.16 | -1229.84 |
| C-0702 | 16 | 128 | 192 | 8192 | 2 | 242.50 | 8.25 | 204.00 | 257.00 | 5.58 | 717.33 | 10.71 | 2.72 | 6144.00 | 2731.33 | 682.16 | -1331.84 |
| C-0703 | 16 | 256 | 384 | 1024 | 1 | 485.00 | 1.03 | 102.00 | 32.12 | 5.58 | 625.73 | 12.27 | 3.12 | 6144.00 | 2639.73 | 773.75 | -1240.25 |
| C-0704 | 16 | 256 | 384 | 1024 | 2 | 485.00 | 1.03 | 204.00 | 32.12 | 5.58 | 727.73 | 10.55 | 2.68 | 6144.00 | 2741.73 | 671.75 | -1342.25 |
| C-0705 | 16 | 256 | 384 | 4096 | 1 | 485.00 | 4.12 | 102.00 | 128.50 | 5.58 | 725.20 | 10.59 | 2.69 | 6144.00 | 2739.20 | 674.28 | -1339.72 |
| C-0706 | 16 | 256 | 384 | 4096 | 2 | 485.00 | 4.12 | 204.00 | 128.50 | 5.58 | 827.20 | 9.28 | 2.36 | 6144.00 | 2841.20 | 572.28 | -1441.72 |
| C-0707 | 16 | 256 | 384 | 8192 | 1 | 485.00 | 8.25 | 102.00 | 257.00 | 5.58 | 857.83 | 8.95 | 2.27 | 6144.00 | 2871.83 | 541.66 | -1472.34 |
| C-0708 | 16 | 256 | 384 | 8192 | 2 | 485.00 | 8.25 | 204.00 | 257.00 | 5.58 | 959.83 | 8.00 | 2.03 | 6144.00 | 2973.83 | 439.66 | -1574.34 |
| C-0709 | 16 | 384 | 576 | 1024 | 1 | 727.50 | 1.03 | 102.00 | 32.12 | 5.58 | 868.23 | 8.85 | 2.25 | 6144.00 | 2882.23 | 531.25 | -1482.75 |
| C-0710 | 16 | 384 | 576 | 1024 | 2 | 727.50 | 1.03 | 204.00 | 32.12 | 5.58 | 970.23 | 7.92 | 2.01 | 6144.00 | 2984.23 | 429.25 | -1584.75 |
| C-0711 | 16 | 384 | 576 | 4096 | 1 | 727.50 | 4.12 | 102.00 | 128.50 | 5.58 | 967.70 | 7.94 | 2.02 | 6144.00 | 2981.70 | 431.78 | -1582.22 |
| C-0712 | 16 | 384 | 576 | 4096 | 2 | 727.50 | 4.12 | 204.00 | 128.50 | 5.58 | 1069.70 | 7.18 | 1.82 | 6144.00 | 3083.70 | 329.78 | -1684.22 |
| C-0713 | 16 | 384 | 576 | 8192 | 1 | 727.50 | 8.25 | 102.00 | 257.00 | 5.58 | 1100.33 | 6.98 | 1.77 | 6144.00 | 3114.33 | 299.16 | -1714.84 |
| C-0714 | 16 | 384 | 576 | 8192 | 2 | 727.50 | 8.25 | 204.00 | 257.00 | 5.58 | 1202.33 | 6.39 | 1.62 | 6144.00 | 3216.33 | 197.16 | -1816.84 |
| C-0715 | 16 | 512 | 768 | 1024 | 1 | 970.00 | 1.03 | 102.00 | 32.12 | 5.58 | 1110.73 | 6.91 | 1.76 | 6144.00 | 3124.73 | 288.75 | -1725.25 |
| C-0716 | 16 | 512 | 768 | 1024 | 2 | 970.00 | 1.03 | 204.00 | 32.12 | 5.58 | 1212.73 | 6.33 | 1.61 | 6144.00 | 3226.73 | 186.75 | -1827.25 |
| C-0717 | 16 | 512 | 768 | 4096 | 1 | 970.00 | 4.12 | 102.00 | 128.50 | 5.58 | 1210.20 | 6.35 | 1.61 | 6144.00 | 3224.20 | 189.28 | -1824.72 |
| C-0718 | 16 | 512 | 768 | 4096 | 2 | 970.00 | 4.12 | 204.00 | 128.50 | 5.58 | 1312.20 | 5.85 | 1.49 | 6144.00 | 3326.20 | 87.28 | -1926.72 |
| C-0719 | 16 | 512 | 768 | 8192 | 1 | 970.00 | 8.25 | 102.00 | 257.00 | 5.58 | 1342.83 | 5.72 | 1.45 | 6144.00 | 3356.83 | 56.66 | -1957.34 |
| C-0720 | 16 | 512 | 768 | 8192 | 2 | 970.00 | 8.25 | 204.00 | 257.00 | 5.58 | 1444.83 | 5.32 | 1.35 | 6144.00 | 3458.83 | -45.34 | -2059.34 |

### C.7　封存历史 N=524,288 token
| 场景 | M | rK | rV | κ | anchor | factor MiB | EB MiB | anchor MiB | active×2 MiB | tail+sel MiB | post MiB | FP16比 | SAW比 | host raw MiB | seal情景 MiB | 余量post MiB | 余量seal MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-0721 | 4 | 64 | 96 | 1024 | 1 | 160.31 | 4.12 | 136.00 | 8.03 | 6.58 | 315.05 | 32.50 | 8.25 | 2048.00 | 2931.05 | 1084.44 | -1531.56 |
| C-0722 | 4 | 64 | 96 | 1024 | 2 | 160.31 | 4.12 | 272.00 | 8.03 | 6.58 | 451.05 | 22.70 | 5.76 | 2048.00 | 3067.05 | 948.44 | -1667.56 |
| C-0723 | 4 | 64 | 96 | 4096 | 1 | 160.31 | 16.50 | 136.00 | 32.12 | 6.58 | 351.52 | 29.13 | 7.40 | 2048.00 | 2967.52 | 1047.97 | -1568.03 |
| C-0724 | 4 | 64 | 96 | 4096 | 2 | 160.31 | 16.50 | 272.00 | 32.12 | 6.58 | 487.52 | 21.00 | 5.33 | 2048.00 | 3103.52 | 911.97 | -1704.03 |
| C-0725 | 4 | 64 | 96 | 8192 | 1 | 160.31 | 33.00 | 136.00 | 64.25 | 6.58 | 400.14 | 25.59 | 6.50 | 2048.00 | 3016.14 | 999.34 | -1616.66 |
| C-0726 | 4 | 64 | 96 | 8192 | 2 | 160.31 | 33.00 | 272.00 | 64.25 | 6.58 | 536.14 | 19.10 | 4.85 | 2048.00 | 3152.14 | 863.34 | -1752.66 |
| C-0727 | 4 | 128 | 192 | 1024 | 1 | 320.62 | 4.12 | 136.00 | 8.03 | 6.58 | 475.36 | 21.54 | 5.47 | 2048.00 | 3091.36 | 924.13 | -1691.87 |
| C-0728 | 4 | 128 | 192 | 1024 | 2 | 320.62 | 4.12 | 272.00 | 8.03 | 6.58 | 611.36 | 16.75 | 4.25 | 2048.00 | 3227.36 | 788.13 | -1827.87 |
| C-0729 | 4 | 128 | 192 | 4096 | 1 | 320.62 | 16.50 | 136.00 | 32.12 | 6.58 | 511.83 | 20.01 | 5.08 | 2048.00 | 3127.83 | 887.66 | -1728.34 |
| C-0730 | 4 | 128 | 192 | 4096 | 2 | 320.62 | 16.50 | 272.00 | 32.12 | 6.58 | 647.83 | 15.81 | 4.01 | 2048.00 | 3263.83 | 751.66 | -1864.34 |
| C-0731 | 4 | 128 | 192 | 8192 | 1 | 320.62 | 33.00 | 136.00 | 64.25 | 6.58 | 560.45 | 18.27 | 4.64 | 2048.00 | 3176.45 | 839.03 | -1776.97 |
| C-0732 | 4 | 128 | 192 | 8192 | 2 | 320.62 | 33.00 | 272.00 | 64.25 | 6.58 | 696.45 | 14.70 | 3.73 | 2048.00 | 3312.45 | 703.03 | -1912.97 |
| C-0733 | 4 | 256 | 384 | 1024 | 1 | 641.25 | 4.12 | 136.00 | 8.03 | 6.58 | 795.98 | 12.86 | 3.27 | 2048.00 | 3411.98 | 603.50 | -2012.50 |
| C-0734 | 4 | 256 | 384 | 1024 | 2 | 641.25 | 4.12 | 272.00 | 8.03 | 6.58 | 931.98 | 10.99 | 2.79 | 2048.00 | 3547.98 | 467.50 | -2148.50 |
| C-0735 | 4 | 256 | 384 | 4096 | 1 | 641.25 | 16.50 | 136.00 | 32.12 | 6.58 | 832.45 | 12.30 | 3.12 | 2048.00 | 3448.45 | 567.03 | -2048.97 |
| C-0736 | 4 | 256 | 384 | 4096 | 2 | 641.25 | 16.50 | 272.00 | 32.12 | 6.58 | 968.45 | 10.57 | 2.68 | 2048.00 | 3584.45 | 431.03 | -2184.97 |
| C-0737 | 4 | 256 | 384 | 8192 | 1 | 641.25 | 33.00 | 136.00 | 64.25 | 6.58 | 881.08 | 11.62 | 2.95 | 2048.00 | 3497.08 | 518.41 | -2097.59 |
| C-0738 | 4 | 256 | 384 | 8192 | 2 | 641.25 | 33.00 | 272.00 | 64.25 | 6.58 | 1017.08 | 10.07 | 2.56 | 2048.00 | 3633.08 | 382.41 | -2233.59 |
| C-0739 | 4 | 384 | 576 | 1024 | 1 | 961.88 | 4.12 | 136.00 | 8.03 | 6.58 | 1116.61 | 9.17 | 2.33 | 2048.00 | 3732.61 | 282.88 | -2333.12 |
| C-0740 | 4 | 384 | 576 | 1024 | 2 | 961.88 | 4.12 | 272.00 | 8.03 | 6.58 | 1252.61 | 8.17 | 2.08 | 2048.00 | 3868.61 | 146.88 | -2469.12 |
| C-0741 | 4 | 384 | 576 | 4096 | 1 | 961.88 | 16.50 | 136.00 | 32.12 | 6.58 | 1153.08 | 8.88 | 2.25 | 2048.00 | 3769.08 | 246.41 | -2369.59 |
| C-0742 | 4 | 384 | 576 | 4096 | 2 | 961.88 | 16.50 | 272.00 | 32.12 | 6.58 | 1289.08 | 7.94 | 2.02 | 2048.00 | 3905.08 | 110.41 | -2505.59 |
| C-0743 | 4 | 384 | 576 | 8192 | 1 | 961.88 | 33.00 | 136.00 | 64.25 | 6.58 | 1201.70 | 8.52 | 2.16 | 2048.00 | 3817.70 | 197.78 | -2418.22 |
| C-0744 | 4 | 384 | 576 | 8192 | 2 | 961.88 | 33.00 | 272.00 | 64.25 | 6.58 | 1337.70 | 7.65 | 1.94 | 2048.00 | 3953.70 | 61.78 | -2554.22 |
| C-0745 | 4 | 512 | 768 | 1024 | 1 | 1282.50 | 4.12 | 136.00 | 8.03 | 6.58 | 1437.23 | 7.12 | 1.81 | 2048.00 | 4053.23 | -37.75 | -2653.75 |
| C-0746 | 4 | 512 | 768 | 1024 | 2 | 1282.50 | 4.12 | 272.00 | 8.03 | 6.58 | 1573.23 | 6.51 | 1.65 | 2048.00 | 4189.23 | -173.75 | -2789.75 |
| C-0747 | 4 | 512 | 768 | 4096 | 1 | 1282.50 | 16.50 | 136.00 | 32.12 | 6.58 | 1473.70 | 6.95 | 1.76 | 2048.00 | 4089.70 | -74.22 | -2690.22 |
| C-0748 | 4 | 512 | 768 | 4096 | 2 | 1282.50 | 16.50 | 272.00 | 32.12 | 6.58 | 1609.70 | 6.36 | 1.62 | 2048.00 | 4225.70 | -210.22 | -2826.22 |
| C-0749 | 4 | 512 | 768 | 8192 | 1 | 1282.50 | 33.00 | 136.00 | 64.25 | 6.58 | 1522.33 | 6.73 | 1.71 | 2048.00 | 4138.33 | -122.84 | -2738.84 |
| C-0750 | 4 | 512 | 768 | 8192 | 2 | 1282.50 | 33.00 | 272.00 | 64.25 | 6.58 | 1658.33 | 6.17 | 1.57 | 2048.00 | 4274.33 | -258.84 | -2874.84 |
| C-0751 | 8 | 64 | 96 | 1024 | 1 | 160.62 | 3.09 | 136.00 | 16.06 | 6.58 | 322.36 | 31.77 | 8.07 | 4096.00 | 2954.36 | 1077.13 | -1554.87 |
| C-0752 | 8 | 64 | 96 | 1024 | 2 | 160.62 | 3.09 | 272.00 | 16.06 | 6.58 | 458.36 | 22.34 | 5.67 | 4096.00 | 3090.36 | 941.13 | -1690.87 |
| C-0753 | 8 | 64 | 96 | 4096 | 1 | 160.62 | 12.38 | 136.00 | 64.25 | 6.58 | 379.83 | 26.96 | 6.85 | 4096.00 | 3011.83 | 1019.66 | -1612.34 |
| C-0754 | 8 | 64 | 96 | 4096 | 2 | 160.62 | 12.38 | 272.00 | 64.25 | 6.58 | 515.83 | 19.85 | 5.04 | 4096.00 | 3147.83 | 883.66 | -1748.34 |
| C-0755 | 8 | 64 | 96 | 8192 | 1 | 160.62 | 24.75 | 136.00 | 128.50 | 6.58 | 456.45 | 22.43 | 5.70 | 4096.00 | 3088.45 | 943.03 | -1688.97 |
| C-0756 | 8 | 64 | 96 | 8192 | 2 | 160.62 | 24.75 | 272.00 | 128.50 | 6.58 | 592.45 | 17.28 | 4.39 | 4096.00 | 3224.45 | 807.03 | -1824.97 |
| C-0757 | 8 | 128 | 192 | 1024 | 1 | 321.25 | 3.09 | 136.00 | 16.06 | 6.58 | 482.98 | 21.20 | 5.38 | 4096.00 | 3114.98 | 916.50 | -1715.50 |
| C-0758 | 8 | 128 | 192 | 1024 | 2 | 321.25 | 3.09 | 272.00 | 16.06 | 6.58 | 618.98 | 16.54 | 4.20 | 4096.00 | 3250.98 | 780.50 | -1851.50 |
| C-0759 | 8 | 128 | 192 | 4096 | 1 | 321.25 | 12.38 | 136.00 | 64.25 | 6.58 | 540.45 | 18.95 | 4.81 | 4096.00 | 3172.45 | 859.03 | -1772.97 |
| C-0760 | 8 | 128 | 192 | 4096 | 2 | 321.25 | 12.38 | 272.00 | 64.25 | 6.58 | 676.45 | 15.14 | 3.84 | 4096.00 | 3308.45 | 723.03 | -1908.97 |
| C-0761 | 8 | 128 | 192 | 8192 | 1 | 321.25 | 24.75 | 136.00 | 128.50 | 6.58 | 617.08 | 16.59 | 4.21 | 4096.00 | 3249.08 | 782.41 | -1849.59 |
| C-0762 | 8 | 128 | 192 | 8192 | 2 | 321.25 | 24.75 | 272.00 | 128.50 | 6.58 | 753.08 | 13.60 | 3.45 | 4096.00 | 3385.08 | 646.41 | -1985.59 |
| C-0763 | 8 | 256 | 384 | 1024 | 1 | 642.50 | 3.09 | 136.00 | 16.06 | 6.58 | 804.23 | 12.73 | 3.23 | 4096.00 | 3436.23 | 595.25 | -2036.75 |
| C-0764 | 8 | 256 | 384 | 1024 | 2 | 642.50 | 3.09 | 272.00 | 16.06 | 6.58 | 940.23 | 10.89 | 2.77 | 4096.00 | 3572.23 | 459.25 | -2172.75 |
| C-0765 | 8 | 256 | 384 | 4096 | 1 | 642.50 | 12.38 | 136.00 | 64.25 | 6.58 | 861.70 | 11.88 | 3.02 | 4096.00 | 3493.70 | 537.78 | -2094.22 |
| C-0766 | 8 | 256 | 384 | 4096 | 2 | 642.50 | 12.38 | 272.00 | 64.25 | 6.58 | 997.70 | 10.26 | 2.61 | 4096.00 | 3629.70 | 401.78 | -2230.22 |
| C-0767 | 8 | 256 | 384 | 8192 | 1 | 642.50 | 24.75 | 136.00 | 128.50 | 6.58 | 938.33 | 10.91 | 2.77 | 4096.00 | 3570.33 | 461.16 | -2170.84 |
| C-0768 | 8 | 256 | 384 | 8192 | 2 | 642.50 | 24.75 | 272.00 | 128.50 | 6.58 | 1074.33 | 9.53 | 2.42 | 4096.00 | 3706.33 | 325.16 | -2306.84 |
| C-0769 | 8 | 384 | 576 | 1024 | 1 | 963.75 | 3.09 | 136.00 | 16.06 | 6.58 | 1125.48 | 9.10 | 2.31 | 4096.00 | 3757.48 | 274.00 | -2358.00 |
| C-0770 | 8 | 384 | 576 | 1024 | 2 | 963.75 | 3.09 | 272.00 | 16.06 | 6.58 | 1261.48 | 8.12 | 2.06 | 4096.00 | 3893.48 | 138.00 | -2494.00 |
| C-0771 | 8 | 384 | 576 | 4096 | 1 | 963.75 | 12.38 | 136.00 | 64.25 | 6.58 | 1182.95 | 8.66 | 2.20 | 4096.00 | 3814.95 | 216.53 | -2415.47 |
| C-0772 | 8 | 384 | 576 | 4096 | 2 | 963.75 | 12.38 | 272.00 | 64.25 | 6.58 | 1318.95 | 7.76 | 1.97 | 4096.00 | 3950.95 | 80.53 | -2551.47 |
| C-0773 | 8 | 384 | 576 | 8192 | 1 | 963.75 | 24.75 | 136.00 | 128.50 | 6.58 | 1259.58 | 8.13 | 2.06 | 4096.00 | 3891.58 | 139.91 | -2492.09 |
| C-0774 | 8 | 384 | 576 | 8192 | 2 | 963.75 | 24.75 | 272.00 | 128.50 | 6.58 | 1395.58 | 7.34 | 1.86 | 4096.00 | 4027.58 | 3.91 | -2628.09 |
| C-0775 | 8 | 512 | 768 | 1024 | 1 | 1285.00 | 3.09 | 136.00 | 16.06 | 6.58 | 1446.73 | 7.08 | 1.80 | 4096.00 | 4078.73 | -47.25 | -2679.25 |
| C-0776 | 8 | 512 | 768 | 1024 | 2 | 1285.00 | 3.09 | 272.00 | 16.06 | 6.58 | 1582.73 | 6.47 | 1.64 | 4096.00 | 4214.73 | -183.25 | -2815.25 |
| C-0777 | 8 | 512 | 768 | 4096 | 1 | 1285.00 | 12.38 | 136.00 | 64.25 | 6.58 | 1504.20 | 6.81 | 1.73 | 4096.00 | 4136.20 | -104.72 | -2736.72 |
| C-0778 | 8 | 512 | 768 | 4096 | 2 | 1285.00 | 12.38 | 272.00 | 64.25 | 6.58 | 1640.20 | 6.24 | 1.59 | 4096.00 | 4272.20 | -240.72 | -2872.72 |
| C-0779 | 8 | 512 | 768 | 8192 | 1 | 1285.00 | 24.75 | 136.00 | 128.50 | 6.58 | 1580.83 | 6.48 | 1.64 | 4096.00 | 4212.83 | -181.34 | -2813.34 |
| C-0780 | 8 | 512 | 768 | 8192 | 2 | 1285.00 | 24.75 | 272.00 | 128.50 | 6.58 | 1716.83 | 5.96 | 1.51 | 4096.00 | 4348.83 | -317.34 | -2949.34 |
| C-0781 | 12 | 64 | 96 | 1024 | 1 | 160.94 | 2.06 | 136.00 | 24.09 | 6.58 | 329.67 | 31.06 | 7.89 | 6144.00 | 2977.67 | 1069.81 | -1578.19 |
| C-0782 | 12 | 64 | 96 | 1024 | 2 | 160.94 | 2.06 | 272.00 | 24.09 | 6.58 | 465.67 | 21.99 | 5.58 | 6144.00 | 3113.67 | 933.81 | -1714.19 |
| C-0783 | 12 | 64 | 96 | 4096 | 1 | 160.94 | 8.25 | 136.00 | 96.38 | 6.58 | 408.14 | 25.09 | 6.37 | 6144.00 | 3056.14 | 991.34 | -1656.66 |
| C-0784 | 12 | 64 | 96 | 4096 | 2 | 160.94 | 8.25 | 272.00 | 96.38 | 6.58 | 544.14 | 18.82 | 4.78 | 6144.00 | 3192.14 | 855.34 | -1792.66 |
| C-0785 | 12 | 64 | 96 | 8192 | 1 | 160.94 | 16.50 | 136.00 | 192.75 | 6.58 | 512.77 | 19.97 | 5.07 | 6144.00 | 3160.77 | 886.72 | -1761.28 |
| C-0786 | 12 | 64 | 96 | 8192 | 2 | 160.94 | 16.50 | 272.00 | 192.75 | 6.58 | 648.77 | 15.78 | 4.01 | 6144.00 | 3296.77 | 750.72 | -1897.28 |
| C-0787 | 12 | 128 | 192 | 1024 | 1 | 321.88 | 2.06 | 136.00 | 24.09 | 6.58 | 490.61 | 20.87 | 5.30 | 6144.00 | 3138.61 | 908.88 | -1739.12 |
| C-0788 | 12 | 128 | 192 | 1024 | 2 | 321.88 | 2.06 | 272.00 | 24.09 | 6.58 | 626.61 | 16.34 | 4.15 | 6144.00 | 3274.61 | 772.88 | -1875.12 |
| C-0789 | 12 | 128 | 192 | 4096 | 1 | 321.88 | 8.25 | 136.00 | 96.38 | 6.58 | 569.08 | 17.99 | 4.57 | 6144.00 | 3217.08 | 830.41 | -1817.59 |
| C-0790 | 12 | 128 | 192 | 4096 | 2 | 321.88 | 8.25 | 272.00 | 96.38 | 6.58 | 705.08 | 14.52 | 3.69 | 6144.00 | 3353.08 | 694.41 | -1953.59 |
| C-0791 | 12 | 128 | 192 | 8192 | 1 | 321.88 | 16.50 | 136.00 | 192.75 | 6.58 | 673.70 | 15.20 | 3.86 | 6144.00 | 3321.70 | 725.78 | -1922.22 |
| C-0792 | 12 | 128 | 192 | 8192 | 2 | 321.88 | 16.50 | 272.00 | 192.75 | 6.58 | 809.70 | 12.65 | 3.21 | 6144.00 | 3457.70 | 589.78 | -2058.22 |
| C-0793 | 12 | 256 | 384 | 1024 | 1 | 643.75 | 2.06 | 136.00 | 24.09 | 6.58 | 812.48 | 12.60 | 3.20 | 6144.00 | 3460.48 | 587.00 | -2061.00 |
| C-0794 | 12 | 256 | 384 | 1024 | 2 | 643.75 | 2.06 | 272.00 | 24.09 | 6.58 | 948.48 | 10.80 | 2.74 | 6144.00 | 3596.48 | 451.00 | -2197.00 |
| C-0795 | 12 | 256 | 384 | 4096 | 1 | 643.75 | 8.25 | 136.00 | 96.38 | 6.58 | 890.95 | 11.49 | 2.92 | 6144.00 | 3538.95 | 508.53 | -2139.47 |
| C-0796 | 12 | 256 | 384 | 4096 | 2 | 643.75 | 8.25 | 272.00 | 96.38 | 6.58 | 1026.95 | 9.97 | 2.53 | 6144.00 | 3674.95 | 372.53 | -2275.47 |
| C-0797 | 12 | 256 | 384 | 8192 | 1 | 643.75 | 16.50 | 136.00 | 192.75 | 6.58 | 995.58 | 10.29 | 2.61 | 6144.00 | 3643.58 | 403.91 | -2244.09 |
| C-0798 | 12 | 256 | 384 | 8192 | 2 | 643.75 | 16.50 | 272.00 | 192.75 | 6.58 | 1131.58 | 9.05 | 2.30 | 6144.00 | 3779.58 | 267.91 | -2380.09 |
| C-0799 | 12 | 384 | 576 | 1024 | 1 | 965.62 | 2.06 | 136.00 | 24.09 | 6.58 | 1134.36 | 9.03 | 2.29 | 6144.00 | 3782.36 | 265.13 | -2382.87 |
| C-0800 | 12 | 384 | 576 | 1024 | 2 | 965.62 | 2.06 | 272.00 | 24.09 | 6.58 | 1270.36 | 8.06 | 2.05 | 6144.00 | 3918.36 | 129.13 | -2518.87 |
| C-0801 | 12 | 384 | 576 | 4096 | 1 | 965.62 | 8.25 | 136.00 | 96.38 | 6.58 | 1212.83 | 8.44 | 2.14 | 6144.00 | 3860.83 | 186.66 | -2461.34 |
| C-0802 | 12 | 384 | 576 | 4096 | 2 | 965.62 | 8.25 | 272.00 | 96.38 | 6.58 | 1348.83 | 7.59 | 1.93 | 6144.00 | 3996.83 | 50.66 | -2597.34 |
| C-0803 | 12 | 384 | 576 | 8192 | 1 | 965.62 | 16.50 | 136.00 | 192.75 | 6.58 | 1317.45 | 7.77 | 1.97 | 6144.00 | 3965.45 | 82.03 | -2565.97 |
| C-0804 | 12 | 384 | 576 | 8192 | 2 | 965.62 | 16.50 | 272.00 | 192.75 | 6.58 | 1453.45 | 7.05 | 1.79 | 6144.00 | 4101.45 | -53.97 | -2701.97 |
| C-0805 | 12 | 512 | 768 | 1024 | 1 | 1287.50 | 2.06 | 136.00 | 24.09 | 6.58 | 1456.23 | 7.03 | 1.79 | 6144.00 | 4104.23 | -56.75 | -2704.75 |
| C-0806 | 12 | 512 | 768 | 1024 | 2 | 1287.50 | 2.06 | 272.00 | 24.09 | 6.58 | 1592.23 | 6.43 | 1.63 | 6144.00 | 4240.23 | -192.75 | -2840.75 |
| C-0807 | 12 | 512 | 768 | 4096 | 1 | 1287.50 | 8.25 | 136.00 | 96.38 | 6.58 | 1534.70 | 6.67 | 1.69 | 6144.00 | 4182.70 | -135.22 | -2783.22 |
| C-0808 | 12 | 512 | 768 | 4096 | 2 | 1287.50 | 8.25 | 272.00 | 96.38 | 6.58 | 1670.70 | 6.13 | 1.56 | 6144.00 | 4318.70 | -271.22 | -2919.22 |
| C-0809 | 12 | 512 | 768 | 8192 | 1 | 1287.50 | 16.50 | 136.00 | 192.75 | 6.58 | 1639.33 | 6.25 | 1.59 | 6144.00 | 4287.33 | -239.84 | -2887.84 |
| C-0810 | 12 | 512 | 768 | 8192 | 2 | 1287.50 | 16.50 | 272.00 | 192.75 | 6.58 | 1775.33 | 5.77 | 1.46 | 6144.00 | 4423.33 | -375.84 | -3023.84 |
| C-0811 | 16 | 64 | 96 | 1024 | 1 | 161.25 | 1.03 | 136.00 | 32.12 | 6.58 | 336.98 | 30.39 | 7.72 | 8192.00 | 3000.98 | 1062.50 | -1601.50 |
| C-0812 | 16 | 64 | 96 | 1024 | 2 | 161.25 | 1.03 | 272.00 | 32.12 | 6.58 | 472.98 | 21.65 | 5.50 | 8192.00 | 3136.98 | 926.50 | -1737.50 |
| C-0813 | 16 | 64 | 96 | 4096 | 1 | 161.25 | 4.12 | 136.00 | 128.50 | 6.58 | 436.45 | 23.46 | 5.96 | 8192.00 | 3100.45 | 963.03 | -1700.97 |
| C-0814 | 16 | 64 | 96 | 4096 | 2 | 161.25 | 4.12 | 272.00 | 128.50 | 6.58 | 572.45 | 17.89 | 4.54 | 8192.00 | 3236.45 | 827.03 | -1836.97 |
| C-0815 | 16 | 64 | 96 | 8192 | 1 | 161.25 | 8.25 | 136.00 | 257.00 | 6.58 | 569.08 | 17.99 | 4.57 | 8192.00 | 3233.08 | 830.41 | -1833.59 |
| C-0816 | 16 | 64 | 96 | 8192 | 2 | 161.25 | 8.25 | 272.00 | 257.00 | 6.58 | 705.08 | 14.52 | 3.69 | 8192.00 | 3369.08 | 694.41 | -1969.59 |
| C-0817 | 16 | 128 | 192 | 1024 | 1 | 322.50 | 1.03 | 136.00 | 32.12 | 6.58 | 498.23 | 20.55 | 5.22 | 8192.00 | 3162.23 | 901.25 | -1762.75 |
| C-0818 | 16 | 128 | 192 | 1024 | 2 | 322.50 | 1.03 | 272.00 | 32.12 | 6.58 | 634.23 | 16.15 | 4.10 | 8192.00 | 3298.23 | 765.25 | -1898.75 |
| C-0819 | 16 | 128 | 192 | 4096 | 1 | 322.50 | 4.12 | 136.00 | 128.50 | 6.58 | 597.70 | 17.13 | 4.35 | 8192.00 | 3261.70 | 801.78 | -1862.22 |
| C-0820 | 16 | 128 | 192 | 4096 | 2 | 322.50 | 4.12 | 272.00 | 128.50 | 6.58 | 733.70 | 13.96 | 3.54 | 8192.00 | 3397.70 | 665.78 | -1998.22 |
| C-0821 | 16 | 128 | 192 | 8192 | 1 | 322.50 | 8.25 | 136.00 | 257.00 | 6.58 | 730.33 | 14.02 | 3.56 | 8192.00 | 3394.33 | 669.16 | -1994.84 |
| C-0822 | 16 | 128 | 192 | 8192 | 2 | 322.50 | 8.25 | 272.00 | 257.00 | 6.58 | 866.33 | 11.82 | 3.00 | 8192.00 | 3530.33 | 533.16 | -2130.84 |
| C-0823 | 16 | 256 | 384 | 1024 | 1 | 645.00 | 1.03 | 136.00 | 32.12 | 6.58 | 820.73 | 12.48 | 3.17 | 8192.00 | 3484.73 | 578.75 | -2085.25 |
| C-0824 | 16 | 256 | 384 | 1024 | 2 | 645.00 | 1.03 | 272.00 | 32.12 | 6.58 | 956.73 | 10.70 | 2.72 | 8192.00 | 3620.73 | 442.75 | -2221.25 |
| C-0825 | 16 | 256 | 384 | 4096 | 1 | 645.00 | 4.12 | 136.00 | 128.50 | 6.58 | 920.20 | 11.13 | 2.83 | 8192.00 | 3584.20 | 479.28 | -2184.72 |
| C-0826 | 16 | 256 | 384 | 4096 | 2 | 645.00 | 4.12 | 272.00 | 128.50 | 6.58 | 1056.20 | 9.70 | 2.46 | 8192.00 | 3720.20 | 343.28 | -2320.72 |
| C-0827 | 16 | 256 | 384 | 8192 | 1 | 645.00 | 8.25 | 136.00 | 257.00 | 6.58 | 1052.83 | 9.73 | 2.47 | 8192.00 | 3716.83 | 346.66 | -2317.34 |
| C-0828 | 16 | 256 | 384 | 8192 | 2 | 645.00 | 8.25 | 272.00 | 257.00 | 6.58 | 1188.83 | 8.61 | 2.19 | 8192.00 | 3852.83 | 210.66 | -2453.34 |
| C-0829 | 16 | 384 | 576 | 1024 | 1 | 967.50 | 1.03 | 136.00 | 32.12 | 6.58 | 1143.23 | 8.96 | 2.27 | 8192.00 | 3807.23 | 256.25 | -2407.75 |
| C-0830 | 16 | 384 | 576 | 1024 | 2 | 967.50 | 1.03 | 272.00 | 32.12 | 6.58 | 1279.23 | 8.00 | 2.03 | 8192.00 | 3943.23 | 120.25 | -2543.75 |
| C-0831 | 16 | 384 | 576 | 4096 | 1 | 967.50 | 4.12 | 136.00 | 128.50 | 6.58 | 1242.70 | 8.24 | 2.09 | 8192.00 | 3906.70 | 156.78 | -2507.22 |
| C-0832 | 16 | 384 | 576 | 4096 | 2 | 967.50 | 4.12 | 272.00 | 128.50 | 6.58 | 1378.70 | 7.43 | 1.89 | 8192.00 | 4042.70 | 20.78 | -2643.22 |
| C-0833 | 16 | 384 | 576 | 8192 | 1 | 967.50 | 8.25 | 136.00 | 257.00 | 6.58 | 1375.33 | 7.45 | 1.89 | 8192.00 | 4039.33 | 24.16 | -2639.84 |
| C-0834 | 16 | 384 | 576 | 8192 | 2 | 967.50 | 8.25 | 272.00 | 257.00 | 6.58 | 1511.33 | 6.78 | 1.72 | 8192.00 | 4175.33 | -111.84 | -2775.84 |
| C-0835 | 16 | 512 | 768 | 1024 | 1 | 1290.00 | 1.03 | 136.00 | 32.12 | 6.58 | 1465.73 | 6.99 | 1.77 | 8192.00 | 4129.73 | -66.25 | -2730.25 |
| C-0836 | 16 | 512 | 768 | 1024 | 2 | 1290.00 | 1.03 | 272.00 | 32.12 | 6.58 | 1601.73 | 6.39 | 1.62 | 8192.00 | 4265.73 | -202.25 | -2866.25 |
| C-0837 | 16 | 512 | 768 | 4096 | 1 | 1290.00 | 4.12 | 136.00 | 128.50 | 6.58 | 1565.20 | 6.54 | 1.66 | 8192.00 | 4229.20 | -165.72 | -2829.72 |
| C-0838 | 16 | 512 | 768 | 4096 | 2 | 1290.00 | 4.12 | 272.00 | 128.50 | 6.58 | 1701.20 | 6.02 | 1.53 | 8192.00 | 4365.20 | -301.72 | -2965.72 |
| C-0839 | 16 | 512 | 768 | 8192 | 1 | 1290.00 | 8.25 | 136.00 | 257.00 | 6.58 | 1697.83 | 6.03 | 1.53 | 8192.00 | 4361.83 | -298.34 | -2962.34 |
| C-0840 | 16 | 512 | 768 | 8192 | 2 | 1290.00 | 8.25 | 272.00 | 257.00 | 6.58 | 1833.83 | 5.58 | 1.42 | 8192.00 | 4497.83 | -434.34 | -3098.34 |

### C.8 代表性候选的实施顺序索引（非质量排名）
| N | 回查ID | M | rank K/V | κ | anchor | post MiB | host raw MiB | seal情景 MiB | 余量post | 余量seal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16384 | C-0001 | 4 | 64/96 | 1024 | 1 | 24.42 | 64.00 | 121.67 | 1375.06 | 1277.81 |
| 16384 | C-0039 | 8 | 128/192 | 4096 | 1 | 94.83 | 128.00 | 208.08 | 1304.66 | 1191.41 |
| 16384 | C-0084 | 12 | 384/576 | 8192 | 2 | 256.08 | 192.00 | 385.33 | 1143.41 | 1014.16 |
| 16384 | C-0120 | 16 | 512/768 | 8192 | 2 | 326.45 | 256.00 | 471.70 | 1073.03 | 927.78 |
| 32768 | C-0121 | 4 | 64/96 | 1024 | 1 | 33.80 | 128.00 | 212.30 | 1365.69 | 1187.19 |
| 32768 | C-0159 | 8 | 128/192 | 4096 | 1 | 109.20 | 256.00 | 303.70 | 1290.28 | 1095.78 |
| 32768 | C-0204 | 12 | 384/576 | 8192 | 2 | 294.70 | 384.00 | 505.20 | 1104.78 | 894.28 |
| 32768 | C-0240 | 16 | 512/768 | 8192 | 2 | 375.08 | 512.00 | 601.58 | 1024.41 | 797.91 |
| 65536 | C-0241 | 4 | 64/96 | 1024 | 1 | 52.55 | 256.00 | 393.55 | 1346.94 | 1005.94 |
| 65536 | C-0279 | 8 | 128/192 | 4096 | 1 | 137.95 | 512.00 | 494.95 | 1261.53 | 904.53 |
| 65536 | C-0324 | 12 | 384/576 | 8192 | 2 | 371.95 | 768.00 | 744.95 | 1027.53 | 654.53 |
| 65536 | C-0360 | 16 | 512/768 | 8192 | 2 | 472.33 | 1024.00 | 861.33 | 927.16 | 538.16 |
| 131072 | C-0361 | 4 | 64/96 | 1024 | 1 | 90.05 | 512.00 | 756.05 | 1309.44 | 643.44 |
| 131072 | C-0399 | 8 | 128/192 | 4096 | 1 | 195.45 | 1024.00 | 877.45 | 1204.03 | 522.03 |
| 131072 | C-0444 | 12 | 384/576 | 8192 | 2 | 526.45 | 1536.00 | 1224.45 | 873.03 | 175.03 |
| 131072 | C-0480 | 16 | 512/768 | 8192 | 2 | 666.83 | 2048.00 | 1380.83 | 732.66 | 18.66 |
| 262144 | C-0481 | 4 | 64/96 | 1024 | 1 | 165.05 | 1024.00 | 1481.05 | 1234.44 | -81.56 |
| 262144 | C-0519 | 8 | 128/192 | 4096 | 1 | 310.45 | 2048.00 | 1642.45 | 1089.03 | -242.97 |
| 262144 | C-0564 | 12 | 384/576 | 8192 | 2 | 835.45 | 3072.00 | 2183.45 | 564.03 | -783.97 |
| 262144 | C-0600 | 16 | 512/768 | 8192 | 2 | 1055.83 | 4096.00 | 2419.83 | 343.66 | -1020.34 |
| 393216 | C-0601 | 4 | 64/96 | 1024 | 1 | 240.05 | 1536.00 | 2206.05 | 1159.44 | -806.56 |
| 393216 | C-0639 | 8 | 128/192 | 4096 | 1 | 425.45 | 3072.00 | 2407.45 | 974.03 | -1007.97 |
| 393216 | C-0684 | 12 | 384/576 | 8192 | 2 | 1144.45 | 4608.00 | 3142.45 | 255.03 | -1742.97 |
| 393216 | C-0720 | 16 | 512/768 | 8192 | 2 | 1444.83 | 6144.00 | 3458.83 | -45.34 | -2059.34 |
| 524288 | C-0721 | 4 | 64/96 | 1024 | 1 | 315.05 | 2048.00 | 2931.05 | 1084.44 | -1531.56 |
| 524288 | C-0759 | 8 | 128/192 | 4096 | 1 | 540.45 | 4096.00 | 3172.45 | 859.03 | -1772.97 |
| 524288 | C-0804 | 12 | 384/576 | 8192 | 2 | 1453.45 | 6144.00 | 4101.45 | -53.97 | -2701.97 |
| 524288 | C-0840 | 16 | 512/768 | 8192 | 2 | 1833.83 | 8192.00 | 4497.83 | -434.34 | -3098.34 |

先选 32K 的中等/保守 rank 验证数学和资源，再在 64/128/256K 上取通过质量的候选。rank、κ、M 影响不同的误差来源，不能把便宜的一行当默认。封存后 fit 但 seal 情景超额的行，必须设计 host 或 elastic expert 过渡并实测；有足够后期余量不意味着 GPU 可以先放 4 GiB capture。
## 附录 D：BFLA 工作量与 break-even 网格 [C]
候选参数：block B=64/128/256、query tile Tq=8/16/32、ρ=1/8,1/4,1/2；Kmin=4、Kmax=1024、mandatory=sink+recent 共至多3个 blocks；protected tail=32/128 queries。每个可见 tile 预算 `min(visible, max(mandatory, min(Kmax,max(Kmin,ceil(ρ*visible)))))`。这些是本设计的可计算候选，不是声称 BFLA V2 论文使用的精确配置。full causal token pairs=N(N+1)/2；sparse 上界按每非保护 query tile `min(dense_pairs,rows*k*B)` 加保护尾实际 dense pairs，block selection/partial causal 可能实际更低；未计算真实 attention mass。单 index 假设每 GQA group 一个 32-dim FP16 feature +8 B metadata，十层两 group；tile list scratch 假设4 tile×2 group×max_k×4 B；indexing MAC 只估 dot，不含 projection、sorting、tail 和 dispatch。MAC=(QK+PV)×16 Q heads×256×10 layers×pairs。`理想计算比` 是 pair 下界情景，不是 TTFT。`3倍核可赢?` 假定每 retained pair 成本为 dense 3×、额外 index/selection 10% dense time；若上界 f 满足 3f+0.1<1，则在此成本假设下具备可能性；否则不否定真实 mask 更小或 kernel 更快。
### D.1　N=8,192
| 场景 | B | Tq | ρ | tail | sparse tiles | maxK | 总选块/组/层 | dense pairs | retained上界 | f | tail占比 | dense TMAC | retained TMAC上界 | index GMAC | index MiB | list scratch MiB | 理想计算比 | 3倍核可赢? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-001 | 64 | 8 | 1/8 | 32 | 1020 | 16 | 8976 | 33558528 | 4849296 | 0.14450 | 0.00780 | 2.7491 | 0.3973 | 0.0419 | 0.18 | 0.00 | 6.92 | 可探索 |
| D-002 | 64 | 8 | 1/8 | 128 | 1008 | 16 | 8784 | 33558528 | 5529792 | 0.16478 | 0.03100 | 2.7491 | 0.4530 | 0.0410 | 0.18 | 0.00 | 6.07 | 可探索 |
| D-003 | 64 | 8 | 1/4 | 32 | 1020 | 32 | 16912 | 33558528 | 8912528 | 0.26558 | 0.00780 | 2.7491 | 0.7301 | 0.0419 | 0.18 | 0.00 | 3.77 | 可探索 |
| D-004 | 64 | 8 | 1/4 | 128 | 1008 | 32 | 16528 | 33558528 | 9494720 | 0.28293 | 0.03100 | 2.7491 | 0.7778 | 0.0410 | 0.18 | 0.00 | 3.53 | 可探索 |
| D-005 | 64 | 8 | 1/2 | 32 | 1020 | 64 | 33072 | 33558528 | 17186448 | 0.51213 | 0.00780 | 2.7491 | 1.4079 | 0.0419 | 0.18 | 0.00 | 1.95 | 需更低开销 |
| D-006 | 64 | 8 | 1/2 | 128 | 1008 | 63 | 32304 | 33558528 | 17572032 | 0.52362 | 0.03100 | 2.7491 | 1.4395 | 0.0410 | 0.18 | 0.00 | 1.91 | 需更低开销 |
| D-007 | 64 | 16 | 1/8 | 32 | 510 | 16 | 4488 | 33558528 | 4849296 | 0.14450 | 0.00780 | 2.7491 | 0.3973 | 0.0210 | 0.18 | 0.00 | 6.92 | 可探索 |
| D-008 | 64 | 16 | 1/8 | 128 | 504 | 16 | 4392 | 33558528 | 5529792 | 0.16478 | 0.03100 | 2.7491 | 0.4530 | 0.0205 | 0.18 | 0.00 | 6.07 | 可探索 |
| D-009 | 64 | 16 | 1/4 | 32 | 510 | 32 | 8456 | 33558528 | 8912528 | 0.26558 | 0.00780 | 2.7491 | 0.7301 | 0.0210 | 0.18 | 0.00 | 3.77 | 可探索 |
| D-010 | 64 | 16 | 1/4 | 128 | 504 | 32 | 8264 | 33558528 | 9494720 | 0.28293 | 0.03100 | 2.7491 | 0.7778 | 0.0205 | 0.18 | 0.00 | 3.53 | 可探索 |
| D-011 | 64 | 16 | 1/2 | 32 | 510 | 64 | 16536 | 33558528 | 17186448 | 0.51213 | 0.00780 | 2.7491 | 1.4079 | 0.0210 | 0.18 | 0.00 | 1.95 | 需更低开销 |
| D-012 | 64 | 16 | 1/2 | 128 | 504 | 63 | 16152 | 33558528 | 17572032 | 0.52362 | 0.03100 | 2.7491 | 1.4395 | 0.0205 | 0.18 | 0.00 | 1.91 | 需更低开销 |
| D-013 | 64 | 32 | 1/8 | 32 | 255 | 16 | 2244 | 33558528 | 4849296 | 0.14450 | 0.00780 | 2.7491 | 0.3973 | 0.0105 | 0.18 | 0.00 | 6.92 | 可探索 |
| D-014 | 64 | 32 | 1/8 | 128 | 252 | 16 | 2196 | 33558528 | 5529792 | 0.16478 | 0.03100 | 2.7491 | 0.4530 | 0.0102 | 0.18 | 0.00 | 6.07 | 可探索 |
| D-015 | 64 | 32 | 1/4 | 32 | 255 | 32 | 4228 | 33558528 | 8912528 | 0.26558 | 0.00780 | 2.7491 | 0.7301 | 0.0105 | 0.18 | 0.00 | 3.77 | 可探索 |
| D-016 | 64 | 32 | 1/4 | 128 | 252 | 32 | 4132 | 33558528 | 9494720 | 0.28293 | 0.03100 | 2.7491 | 0.7778 | 0.0102 | 0.18 | 0.00 | 3.53 | 可探索 |
| D-017 | 64 | 32 | 1/2 | 32 | 255 | 64 | 8268 | 33558528 | 17186448 | 0.51213 | 0.00780 | 2.7491 | 1.4079 | 0.0105 | 0.18 | 0.00 | 1.95 | 需更低开销 |
| D-018 | 64 | 32 | 1/2 | 128 | 252 | 63 | 8076 | 33558528 | 17572032 | 0.52362 | 0.03100 | 2.7491 | 1.4395 | 0.0102 | 0.18 | 0.00 | 1.91 | 需更低开销 |
| D-019 | 128 | 8 | 1/8 | 32 | 1020 | 8 | 5248 | 33558528 | 5603088 | 0.16696 | 0.00780 | 2.7491 | 0.4590 | 0.0211 | 0.09 | 0.00 | 5.99 | 可探索 |
| D-020 | 128 | 8 | 1/8 | 128 | 1008 | 8 | 5152 | 33558528 | 6283584 | 0.18724 | 0.03100 | 2.7491 | 0.5148 | 0.0206 | 0.09 | 0.00 | 5.34 | 可探索 |
| D-021 | 128 | 8 | 1/4 | 32 | 1020 | 16 | 8928 | 33558528 | 9371408 | 0.27926 | 0.00780 | 2.7491 | 0.7677 | 0.0211 | 0.09 | 0.00 | 3.58 | 可探索 |
| D-022 | 128 | 8 | 1/4 | 128 | 1008 | 16 | 8736 | 33558528 | 9953600 | 0.29660 | 0.03100 | 2.7491 | 0.8154 | 0.0206 | 0.09 | 0.00 | 3.37 | 可探索 |
| D-023 | 128 | 8 | 1/2 | 32 | 1020 | 32 | 16864 | 33558528 | 17497872 | 0.52141 | 0.00780 | 2.7491 | 1.4334 | 0.0211 | 0.09 | 0.00 | 1.92 | 需更低开销 |
| D-024 | 128 | 8 | 1/2 | 128 | 1008 | 32 | 16480 | 33558528 | 17883456 | 0.53290 | 0.03100 | 2.7491 | 1.4650 | 0.0206 | 0.09 | 0.00 | 1.88 | 需更低开销 |
| D-025 | 128 | 16 | 1/8 | 32 | 510 | 8 | 2624 | 33558528 | 5603088 | 0.16696 | 0.00780 | 2.7491 | 0.4590 | 0.0106 | 0.09 | 0.00 | 5.99 | 可探索 |
| D-026 | 128 | 16 | 1/8 | 128 | 504 | 8 | 2576 | 33558528 | 6283584 | 0.18724 | 0.03100 | 2.7491 | 0.5148 | 0.0103 | 0.09 | 0.00 | 5.34 | 可探索 |
| D-027 | 128 | 16 | 1/4 | 32 | 510 | 16 | 4464 | 33558528 | 9371408 | 0.27926 | 0.00780 | 2.7491 | 0.7677 | 0.0106 | 0.09 | 0.00 | 3.58 | 可探索 |
| D-028 | 128 | 16 | 1/4 | 128 | 504 | 16 | 4368 | 33558528 | 9953600 | 0.29660 | 0.03100 | 2.7491 | 0.8154 | 0.0103 | 0.09 | 0.00 | 3.37 | 可探索 |
| D-029 | 128 | 16 | 1/2 | 32 | 510 | 32 | 8432 | 33558528 | 17497872 | 0.52141 | 0.00780 | 2.7491 | 1.4334 | 0.0106 | 0.09 | 0.00 | 1.92 | 需更低开销 |
| D-030 | 128 | 16 | 1/2 | 128 | 504 | 32 | 8240 | 33558528 | 17883456 | 0.53290 | 0.03100 | 2.7491 | 1.4650 | 0.0103 | 0.09 | 0.00 | 1.88 | 需更低开销 |
| D-031 | 128 | 32 | 1/8 | 32 | 255 | 8 | 1312 | 33558528 | 5603088 | 0.16696 | 0.00780 | 2.7491 | 0.4590 | 0.0053 | 0.09 | 0.00 | 5.99 | 可探索 |
| D-032 | 128 | 32 | 1/8 | 128 | 252 | 8 | 1288 | 33558528 | 6283584 | 0.18724 | 0.03100 | 2.7491 | 0.5148 | 0.0052 | 0.09 | 0.00 | 5.34 | 可探索 |
| D-033 | 128 | 32 | 1/4 | 32 | 255 | 16 | 2232 | 33558528 | 9371408 | 0.27926 | 0.00780 | 2.7491 | 0.7677 | 0.0053 | 0.09 | 0.00 | 3.58 | 可探索 |
| D-034 | 128 | 32 | 1/4 | 128 | 252 | 16 | 2184 | 33558528 | 9953600 | 0.29660 | 0.03100 | 2.7491 | 0.8154 | 0.0052 | 0.09 | 0.00 | 3.37 | 可探索 |
| D-035 | 128 | 32 | 1/2 | 32 | 255 | 32 | 4216 | 33558528 | 17497872 | 0.52141 | 0.00780 | 2.7491 | 1.4334 | 0.0053 | 0.09 | 0.00 | 1.92 | 需更低开销 |
| D-036 | 128 | 32 | 1/2 | 128 | 252 | 32 | 4120 | 33558528 | 17883456 | 0.53290 | 0.03100 | 2.7491 | 1.4650 | 0.0052 | 0.09 | 0.00 | 1.88 | 需更低开销 |
| D-037 | 256 | 8 | 1/8 | 32 | 1020 | 4 | 3888 | 33558528 | 8093712 | 0.24118 | 0.00780 | 2.7491 | 0.6630 | 0.0107 | 0.04 | 0.00 | 4.15 | 可探索 |
| D-038 | 256 | 8 | 1/8 | 128 | 1008 | 4 | 3840 | 33558528 | 8774208 | 0.26146 | 0.03100 | 2.7491 | 0.7188 | 0.0105 | 0.04 | 0.00 | 3.82 | 可探索 |
| D-039 | 256 | 8 | 1/4 | 32 | 1020 | 8 | 5152 | 33558528 | 10682384 | 0.31832 | 0.00780 | 2.7491 | 0.8751 | 0.0107 | 0.04 | 0.00 | 3.14 | 需更低开销 |
| D-040 | 256 | 8 | 1/4 | 128 | 1008 | 8 | 5056 | 33558528 | 11264576 | 0.33567 | 0.03100 | 2.7491 | 0.9228 | 0.0105 | 0.04 | 0.00 | 2.98 | 需更低开销 |
| D-041 | 256 | 8 | 1/2 | 32 | 1020 | 16 | 8832 | 33558528 | 18219024 | 0.54290 | 0.00780 | 2.7491 | 1.4925 | 0.0107 | 0.04 | 0.00 | 1.84 | 需更低开销 |
| D-042 | 256 | 8 | 1/2 | 128 | 1008 | 16 | 8640 | 33558528 | 18604608 | 0.55439 | 0.03100 | 2.7491 | 1.5241 | 0.0105 | 0.04 | 0.00 | 1.80 | 需更低开销 |
| D-043 | 256 | 16 | 1/8 | 32 | 510 | 4 | 1944 | 33558528 | 8093712 | 0.24118 | 0.00780 | 2.7491 | 0.6630 | 0.0054 | 0.04 | 0.00 | 4.15 | 可探索 |
| D-044 | 256 | 16 | 1/8 | 128 | 504 | 4 | 1920 | 33558528 | 8774208 | 0.26146 | 0.03100 | 2.7491 | 0.7188 | 0.0052 | 0.04 | 0.00 | 3.82 | 可探索 |
| D-045 | 256 | 16 | 1/4 | 32 | 510 | 8 | 2576 | 33558528 | 10682384 | 0.31832 | 0.00780 | 2.7491 | 0.8751 | 0.0054 | 0.04 | 0.00 | 3.14 | 需更低开销 |
| D-046 | 256 | 16 | 1/4 | 128 | 504 | 8 | 2528 | 33558528 | 11264576 | 0.33567 | 0.03100 | 2.7491 | 0.9228 | 0.0052 | 0.04 | 0.00 | 2.98 | 需更低开销 |
| D-047 | 256 | 16 | 1/2 | 32 | 510 | 16 | 4416 | 33558528 | 18219024 | 0.54290 | 0.00780 | 2.7491 | 1.4925 | 0.0054 | 0.04 | 0.00 | 1.84 | 需更低开销 |
| D-048 | 256 | 16 | 1/2 | 128 | 504 | 16 | 4320 | 33558528 | 18604608 | 0.55439 | 0.03100 | 2.7491 | 1.5241 | 0.0052 | 0.04 | 0.00 | 1.80 | 需更低开销 |
| D-049 | 256 | 32 | 1/8 | 32 | 255 | 4 | 972 | 33558528 | 8093712 | 0.24118 | 0.00780 | 2.7491 | 0.6630 | 0.0027 | 0.04 | 0.00 | 4.15 | 可探索 |
| D-050 | 256 | 32 | 1/8 | 128 | 252 | 4 | 960 | 33558528 | 8774208 | 0.26146 | 0.03100 | 2.7491 | 0.7188 | 0.0026 | 0.04 | 0.00 | 3.82 | 可探索 |
| D-051 | 256 | 32 | 1/4 | 32 | 255 | 8 | 1288 | 33558528 | 10682384 | 0.31832 | 0.00780 | 2.7491 | 0.8751 | 0.0027 | 0.04 | 0.00 | 3.14 | 需更低开销 |
| D-052 | 256 | 32 | 1/4 | 128 | 252 | 8 | 1264 | 33558528 | 11264576 | 0.33567 | 0.03100 | 2.7491 | 0.9228 | 0.0026 | 0.04 | 0.00 | 2.98 | 需更低开销 |
| D-053 | 256 | 32 | 1/2 | 32 | 255 | 16 | 2208 | 33558528 | 18219024 | 0.54290 | 0.00780 | 2.7491 | 1.4925 | 0.0027 | 0.04 | 0.00 | 1.84 | 需更低开销 |
| D-054 | 256 | 32 | 1/2 | 128 | 252 | 16 | 2160 | 33558528 | 18604608 | 0.55439 | 0.03100 | 2.7491 | 1.5241 | 0.0026 | 0.04 | 0.00 | 1.80 | 需更低开销 |

### D.2　N=32,768
| 场景 | B | Tq | ρ | tail | sparse tiles | maxK | 总选块/组/层 | dense pairs | retained上界 | f | tail占比 | dense TMAC | retained TMAC上界 | index GMAC | index MiB | list scratch MiB | 理想计算比 | 3倍核可赢? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-055 | 64 | 8 | 1/8 | 32 | 4092 | 64 | 133200 | 536887296 | 69238416 | 0.12896 | 0.00195 | 43.9818 | 5.6720 | 0.6711 | 0.70 | 0.00 | 7.75 | 可探索 |
| D-056 | 64 | 8 | 1/8 | 128 | 4080 | 64 | 132432 | 536887296 | 71983296 | 0.13408 | 0.00780 | 43.9818 | 5.8969 | 0.6672 | 0.70 | 0.00 | 7.46 | 可探索 |
| D-057 | 64 | 8 | 1/4 | 32 | 4092 | 128 | 263824 | 536887296 | 136117904 | 0.25353 | 0.00195 | 43.9818 | 11.1508 | 0.6711 | 0.70 | 0.00 | 3.94 | 可探索 |
| D-058 | 64 | 8 | 1/4 | 128 | 4080 | 128 | 262288 | 536887296 | 138469568 | 0.25791 | 0.00780 | 43.9818 | 11.3434 | 0.6672 | 0.70 | 0.00 | 3.88 | 可探索 |
| D-059 | 64 | 8 | 1/2 | 32 | 4092 | 256 | 525360 | 536887296 | 270024336 | 0.50294 | 0.00195 | 43.9818 | 22.1204 | 0.6711 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-060 | 64 | 8 | 1/2 | 128 | 4080 | 255 | 522288 | 536887296 | 271589568 | 0.50586 | 0.00780 | 43.9818 | 22.2486 | 0.6672 | 0.70 | 0.01 | 1.98 | 需更低开销 |
| D-061 | 64 | 16 | 1/8 | 32 | 2046 | 64 | 66600 | 536887296 | 69238416 | 0.12896 | 0.00195 | 43.9818 | 5.6720 | 0.3355 | 0.70 | 0.00 | 7.75 | 可探索 |
| D-062 | 64 | 16 | 1/8 | 128 | 2040 | 64 | 66216 | 536887296 | 71983296 | 0.13408 | 0.00780 | 43.9818 | 5.8969 | 0.3336 | 0.70 | 0.00 | 7.46 | 可探索 |
| D-063 | 64 | 16 | 1/4 | 32 | 2046 | 128 | 131912 | 536887296 | 136117904 | 0.25353 | 0.00195 | 43.9818 | 11.1508 | 0.3355 | 0.70 | 0.00 | 3.94 | 可探索 |
| D-064 | 64 | 16 | 1/4 | 128 | 2040 | 128 | 131144 | 536887296 | 138469568 | 0.25791 | 0.00780 | 43.9818 | 11.3434 | 0.3336 | 0.70 | 0.00 | 3.88 | 可探索 |
| D-065 | 64 | 16 | 1/2 | 32 | 2046 | 256 | 262680 | 536887296 | 270024336 | 0.50294 | 0.00195 | 43.9818 | 22.1204 | 0.3355 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-066 | 64 | 16 | 1/2 | 128 | 2040 | 255 | 261144 | 536887296 | 271589568 | 0.50586 | 0.00780 | 43.9818 | 22.2486 | 0.3336 | 0.70 | 0.01 | 1.98 | 需更低开销 |
| D-067 | 64 | 32 | 1/8 | 32 | 1023 | 64 | 33300 | 536887296 | 69238416 | 0.12896 | 0.00195 | 43.9818 | 5.6720 | 0.1678 | 0.70 | 0.00 | 7.75 | 可探索 |
| D-068 | 64 | 32 | 1/8 | 128 | 1020 | 64 | 33108 | 536887296 | 71983296 | 0.13408 | 0.00780 | 43.9818 | 5.8969 | 0.1668 | 0.70 | 0.00 | 7.46 | 可探索 |
| D-069 | 64 | 32 | 1/4 | 32 | 1023 | 128 | 65956 | 536887296 | 136117904 | 0.25353 | 0.00195 | 43.9818 | 11.1508 | 0.1678 | 0.70 | 0.00 | 3.94 | 可探索 |
| D-070 | 64 | 32 | 1/4 | 128 | 1020 | 128 | 65572 | 536887296 | 138469568 | 0.25791 | 0.00780 | 43.9818 | 11.3434 | 0.1668 | 0.70 | 0.00 | 3.88 | 可探索 |
| D-071 | 64 | 32 | 1/2 | 32 | 1023 | 256 | 131340 | 536887296 | 270024336 | 0.50294 | 0.00195 | 43.9818 | 22.1204 | 0.1678 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-072 | 64 | 32 | 1/2 | 128 | 1020 | 255 | 130572 | 536887296 | 271589568 | 0.50586 | 0.00780 | 43.9818 | 22.2486 | 0.1668 | 0.70 | 0.01 | 1.98 | 需更低开销 |
| D-073 | 128 | 8 | 1/8 | 32 | 4092 | 32 | 68128 | 536887296 | 70778640 | 0.13183 | 0.00195 | 43.9818 | 5.7982 | 0.3362 | 0.35 | 0.00 | 7.59 | 可探索 |
| D-074 | 128 | 8 | 1/8 | 128 | 4080 | 32 | 67744 | 536887296 | 73523520 | 0.13694 | 0.00780 | 43.9818 | 6.0230 | 0.3342 | 0.35 | 0.00 | 7.30 | 可探索 |
| D-075 | 128 | 8 | 1/4 | 32 | 4092 | 64 | 133152 | 536887296 | 137363216 | 0.25585 | 0.00195 | 43.9818 | 11.2528 | 0.3362 | 0.35 | 0.00 | 3.91 | 可探索 |
| D-076 | 128 | 8 | 1/4 | 128 | 4080 | 64 | 132384 | 536887296 | 139714880 | 0.26023 | 0.00780 | 43.9818 | 11.4454 | 0.3342 | 0.35 | 0.00 | 3.84 | 可探索 |
| D-077 | 128 | 8 | 1/2 | 32 | 4092 | 128 | 263776 | 536887296 | 271122192 | 0.50499 | 0.00195 | 43.9818 | 22.2103 | 0.3362 | 0.35 | 0.00 | 1.98 | 需更低开销 |
| D-078 | 128 | 8 | 1/2 | 128 | 4080 | 128 | 262240 | 536887296 | 272687424 | 0.50790 | 0.00780 | 43.9818 | 22.3386 | 0.3342 | 0.35 | 0.00 | 1.97 | 需更低开销 |
| D-079 | 128 | 16 | 1/8 | 32 | 2046 | 32 | 34064 | 536887296 | 70778640 | 0.13183 | 0.00195 | 43.9818 | 5.7982 | 0.1681 | 0.35 | 0.00 | 7.59 | 可探索 |
| D-080 | 128 | 16 | 1/8 | 128 | 2040 | 32 | 33872 | 536887296 | 73523520 | 0.13694 | 0.00780 | 43.9818 | 6.0230 | 0.1671 | 0.35 | 0.00 | 7.30 | 可探索 |
| D-081 | 128 | 16 | 1/4 | 32 | 2046 | 64 | 66576 | 536887296 | 137363216 | 0.25585 | 0.00195 | 43.9818 | 11.2528 | 0.1681 | 0.35 | 0.00 | 3.91 | 可探索 |
| D-082 | 128 | 16 | 1/4 | 128 | 2040 | 64 | 66192 | 536887296 | 139714880 | 0.26023 | 0.00780 | 43.9818 | 11.4454 | 0.1671 | 0.35 | 0.00 | 3.84 | 可探索 |
| D-083 | 128 | 16 | 1/2 | 32 | 2046 | 128 | 131888 | 536887296 | 271122192 | 0.50499 | 0.00195 | 43.9818 | 22.2103 | 0.1681 | 0.35 | 0.00 | 1.98 | 需更低开销 |
| D-084 | 128 | 16 | 1/2 | 128 | 2040 | 128 | 131120 | 536887296 | 272687424 | 0.50790 | 0.00780 | 43.9818 | 22.3386 | 0.1671 | 0.35 | 0.00 | 1.97 | 需更低开销 |
| D-085 | 128 | 32 | 1/8 | 32 | 1023 | 32 | 17032 | 536887296 | 70778640 | 0.13183 | 0.00195 | 43.9818 | 5.7982 | 0.0840 | 0.35 | 0.00 | 7.59 | 可探索 |
| D-086 | 128 | 32 | 1/8 | 128 | 1020 | 32 | 16936 | 536887296 | 73523520 | 0.13694 | 0.00780 | 43.9818 | 6.0230 | 0.0836 | 0.35 | 0.00 | 7.30 | 可探索 |
| D-087 | 128 | 32 | 1/4 | 32 | 1023 | 64 | 33288 | 536887296 | 137363216 | 0.25585 | 0.00195 | 43.9818 | 11.2528 | 0.0840 | 0.35 | 0.00 | 3.91 | 可探索 |
| D-088 | 128 | 32 | 1/4 | 128 | 1020 | 64 | 33096 | 536887296 | 139714880 | 0.26023 | 0.00780 | 43.9818 | 11.4454 | 0.0836 | 0.35 | 0.00 | 3.84 | 可探索 |
| D-089 | 128 | 32 | 1/2 | 32 | 1023 | 128 | 65944 | 536887296 | 271122192 | 0.50499 | 0.00195 | 43.9818 | 22.2103 | 0.0840 | 0.35 | 0.00 | 1.98 | 需更低开销 |
| D-090 | 128 | 32 | 1/2 | 128 | 1020 | 128 | 65560 | 536887296 | 272687424 | 0.50790 | 0.00780 | 43.9818 | 22.3386 | 0.0836 | 0.35 | 0.00 | 1.97 | 需更低开销 |
| D-091 | 256 | 8 | 1/8 | 32 | 4092 | 16 | 36096 | 536887296 | 74842128 | 0.13940 | 0.00195 | 43.9818 | 6.1311 | 0.1688 | 0.18 | 0.00 | 7.17 | 可探索 |
| D-092 | 256 | 8 | 1/8 | 128 | 4080 | 16 | 35904 | 536887296 | 77587008 | 0.14451 | 0.00780 | 43.9818 | 6.3559 | 0.1678 | 0.18 | 0.00 | 6.92 | 可探索 |
| D-093 | 256 | 8 | 1/4 | 32 | 4092 | 32 | 68032 | 536887296 | 140247056 | 0.26122 | 0.00195 | 43.9818 | 11.4890 | 0.1688 | 0.18 | 0.00 | 3.83 | 可探索 |
| D-094 | 256 | 8 | 1/4 | 128 | 4080 | 32 | 67648 | 536887296 | 142598720 | 0.26560 | 0.00780 | 43.9818 | 11.6817 | 0.1678 | 0.18 | 0.00 | 3.77 | 可探索 |
| D-095 | 256 | 8 | 1/2 | 32 | 4092 | 64 | 133056 | 536887296 | 273416208 | 0.50926 | 0.00195 | 43.9818 | 22.3983 | 0.1688 | 0.18 | 0.00 | 1.96 | 需更低开销 |
| D-096 | 256 | 8 | 1/2 | 128 | 4080 | 64 | 132288 | 536887296 | 274981440 | 0.51218 | 0.00780 | 43.9818 | 22.5265 | 0.1678 | 0.18 | 0.00 | 1.95 | 需更低开销 |
| D-097 | 256 | 16 | 1/8 | 32 | 2046 | 16 | 18048 | 536887296 | 74842128 | 0.13940 | 0.00195 | 43.9818 | 6.1311 | 0.0844 | 0.18 | 0.00 | 7.17 | 可探索 |
| D-098 | 256 | 16 | 1/8 | 128 | 2040 | 16 | 17952 | 536887296 | 77587008 | 0.14451 | 0.00780 | 43.9818 | 6.3559 | 0.0839 | 0.18 | 0.00 | 6.92 | 可探索 |
| D-099 | 256 | 16 | 1/4 | 32 | 2046 | 32 | 34016 | 536887296 | 140247056 | 0.26122 | 0.00195 | 43.9818 | 11.4890 | 0.0844 | 0.18 | 0.00 | 3.83 | 可探索 |
| D-100 | 256 | 16 | 1/4 | 128 | 2040 | 32 | 33824 | 536887296 | 142598720 | 0.26560 | 0.00780 | 43.9818 | 11.6817 | 0.0839 | 0.18 | 0.00 | 3.77 | 可探索 |
| D-101 | 256 | 16 | 1/2 | 32 | 2046 | 64 | 66528 | 536887296 | 273416208 | 0.50926 | 0.00195 | 43.9818 | 22.3983 | 0.0844 | 0.18 | 0.00 | 1.96 | 需更低开销 |
| D-102 | 256 | 16 | 1/2 | 128 | 2040 | 64 | 66144 | 536887296 | 274981440 | 0.51218 | 0.00780 | 43.9818 | 22.5265 | 0.0839 | 0.18 | 0.00 | 1.95 | 需更低开销 |
| D-103 | 256 | 32 | 1/8 | 32 | 1023 | 16 | 9024 | 536887296 | 74842128 | 0.13940 | 0.00195 | 43.9818 | 6.1311 | 0.0422 | 0.18 | 0.00 | 7.17 | 可探索 |
| D-104 | 256 | 32 | 1/8 | 128 | 1020 | 16 | 8976 | 536887296 | 77587008 | 0.14451 | 0.00780 | 43.9818 | 6.3559 | 0.0419 | 0.18 | 0.00 | 6.92 | 可探索 |
| D-105 | 256 | 32 | 1/4 | 32 | 1023 | 32 | 17008 | 536887296 | 140247056 | 0.26122 | 0.00195 | 43.9818 | 11.4890 | 0.0422 | 0.18 | 0.00 | 3.83 | 可探索 |
| D-106 | 256 | 32 | 1/4 | 128 | 1020 | 32 | 16912 | 536887296 | 142598720 | 0.26560 | 0.00780 | 43.9818 | 11.6817 | 0.0419 | 0.18 | 0.00 | 3.77 | 可探索 |
| D-107 | 256 | 32 | 1/2 | 32 | 1023 | 64 | 33264 | 536887296 | 273416208 | 0.50926 | 0.00195 | 43.9818 | 22.3983 | 0.0422 | 0.18 | 0.00 | 1.96 | 需更低开销 |
| D-108 | 256 | 32 | 1/2 | 128 | 1020 | 64 | 33072 | 536887296 | 274981440 | 0.51218 | 0.00780 | 43.9818 | 22.5265 | 0.0419 | 0.18 | 0.00 | 1.95 | 需更低开销 |

### D.3　N=65,536
| 场景 | B | Tq | ρ | tail | sparse tiles | maxK | 总选块/组/层 | dense pairs | retained上界 | f | tail占比 | dense TMAC | retained TMAC上界 | index GMAC | index MiB | list scratch MiB | 理想计算比 | 3倍核可赢? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-109 | 64 | 8 | 1/8 | 32 | 8188 | 128 | 528208 | 2147516416 | 272531088 | 0.12691 | 0.00098 | 175.9245 | 22.3257 | 2.6844 | 1.41 | 0.00 | 7.88 | 可探索 |
| D-110 | 64 | 8 | 1/8 | 128 | 8176 | 128 | 526672 | 2147516416 | 278028480 | 0.12947 | 0.00390 | 175.9245 | 22.7761 | 2.6765 | 1.41 | 0.00 | 7.72 | 可探索 |
| D-111 | 64 | 8 | 1/4 | 32 | 8188 | 256 | 1051792 | 2147516416 | 540606096 | 0.25174 | 0.00098 | 175.9245 | 44.2865 | 2.6844 | 1.41 | 0.01 | 3.97 | 可探索 |
| D-112 | 64 | 8 | 1/4 | 128 | 8176 | 256 | 1048720 | 2147516416 | 545317056 | 0.25393 | 0.00390 | 175.9245 | 44.6724 | 2.6765 | 1.41 | 0.01 | 3.94 | 可探索 |
| D-113 | 64 | 8 | 1/2 | 32 | 8188 | 512 | 2099248 | 2147516416 | 1076903568 | 0.50146 | 0.00098 | 175.9245 | 88.2199 | 2.6844 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-114 | 64 | 8 | 1/2 | 128 | 8176 | 511 | 2093104 | 2147516416 | 1080041664 | 0.50293 | 0.00390 | 175.9245 | 88.4770 | 2.6765 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-115 | 64 | 16 | 1/8 | 32 | 4094 | 128 | 264104 | 2147516416 | 272531088 | 0.12691 | 0.00098 | 175.9245 | 22.3257 | 1.3422 | 1.41 | 0.00 | 7.88 | 可探索 |
| D-116 | 64 | 16 | 1/8 | 128 | 4088 | 128 | 263336 | 2147516416 | 278028480 | 0.12947 | 0.00390 | 175.9245 | 22.7761 | 1.3382 | 1.41 | 0.00 | 7.72 | 可探索 |
| D-117 | 64 | 16 | 1/4 | 32 | 4094 | 256 | 525896 | 2147516416 | 540606096 | 0.25174 | 0.00098 | 175.9245 | 44.2865 | 1.3422 | 1.41 | 0.01 | 3.97 | 可探索 |
| D-118 | 64 | 16 | 1/4 | 128 | 4088 | 256 | 524360 | 2147516416 | 545317056 | 0.25393 | 0.00390 | 175.9245 | 44.6724 | 1.3382 | 1.41 | 0.01 | 3.94 | 可探索 |
| D-119 | 64 | 16 | 1/2 | 32 | 4094 | 512 | 1049624 | 2147516416 | 1076903568 | 0.50146 | 0.00098 | 175.9245 | 88.2199 | 1.3422 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-120 | 64 | 16 | 1/2 | 128 | 4088 | 511 | 1046552 | 2147516416 | 1080041664 | 0.50293 | 0.00390 | 175.9245 | 88.4770 | 1.3382 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-121 | 64 | 32 | 1/8 | 32 | 2047 | 128 | 132052 | 2147516416 | 272531088 | 0.12691 | 0.00098 | 175.9245 | 22.3257 | 0.6711 | 1.41 | 0.00 | 7.88 | 可探索 |
| D-122 | 64 | 32 | 1/8 | 128 | 2044 | 128 | 131668 | 2147516416 | 278028480 | 0.12947 | 0.00390 | 175.9245 | 22.7761 | 0.6691 | 1.41 | 0.00 | 7.72 | 可探索 |
| D-123 | 64 | 32 | 1/4 | 32 | 2047 | 256 | 262948 | 2147516416 | 540606096 | 0.25174 | 0.00098 | 175.9245 | 44.2865 | 0.6711 | 1.41 | 0.01 | 3.97 | 可探索 |
| D-124 | 64 | 32 | 1/4 | 128 | 2044 | 256 | 262180 | 2147516416 | 545317056 | 0.25393 | 0.00390 | 175.9245 | 44.6724 | 0.6691 | 1.41 | 0.01 | 3.94 | 可探索 |
| D-125 | 64 | 32 | 1/2 | 32 | 2047 | 512 | 524812 | 2147516416 | 1076903568 | 0.50146 | 0.00098 | 175.9245 | 88.2199 | 0.6711 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-126 | 64 | 32 | 1/2 | 128 | 2044 | 511 | 523276 | 2147516416 | 1080041664 | 0.50293 | 0.00390 | 175.9245 | 88.4770 | 0.6691 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-127 | 128 | 8 | 1/8 | 32 | 8188 | 64 | 266656 | 2147516416 | 275119888 | 0.12811 | 0.00098 | 175.9245 | 22.5378 | 1.3435 | 0.70 | 0.00 | 7.81 | 可探索 |
| D-128 | 128 | 8 | 1/8 | 128 | 8176 | 64 | 265888 | 2147516416 | 280617280 | 0.13067 | 0.00390 | 175.9245 | 22.9882 | 1.3396 | 0.70 | 0.00 | 7.65 | 可探索 |
| D-129 | 128 | 8 | 1/4 | 32 | 8188 | 128 | 528160 | 2147516416 | 542899984 | 0.25280 | 0.00098 | 175.9245 | 44.4744 | 1.3435 | 0.70 | 0.00 | 3.96 | 可探索 |
| D-130 | 128 | 8 | 1/4 | 128 | 8176 | 128 | 526624 | 2147516416 | 547610944 | 0.25500 | 0.00390 | 175.9245 | 44.8603 | 1.3396 | 0.70 | 0.00 | 3.92 | 可探索 |
| D-131 | 128 | 8 | 1/2 | 32 | 8188 | 256 | 1051744 | 2147516416 | 1079050000 | 0.50246 | 0.00098 | 175.9245 | 88.3958 | 1.3435 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-132 | 128 | 8 | 1/2 | 128 | 8176 | 256 | 1048672 | 2147516416 | 1082188096 | 0.50393 | 0.00390 | 175.9245 | 88.6528 | 1.3396 | 0.70 | 0.01 | 1.98 | 需更低开销 |
| D-133 | 128 | 16 | 1/8 | 32 | 4094 | 64 | 133328 | 2147516416 | 275119888 | 0.12811 | 0.00098 | 175.9245 | 22.5378 | 0.6717 | 0.70 | 0.00 | 7.81 | 可探索 |
| D-134 | 128 | 16 | 1/8 | 128 | 4088 | 64 | 132944 | 2147516416 | 280617280 | 0.13067 | 0.00390 | 175.9245 | 22.9882 | 0.6698 | 0.70 | 0.00 | 7.65 | 可探索 |
| D-135 | 128 | 16 | 1/4 | 32 | 4094 | 128 | 264080 | 2147516416 | 542899984 | 0.25280 | 0.00098 | 175.9245 | 44.4744 | 0.6717 | 0.70 | 0.00 | 3.96 | 可探索 |
| D-136 | 128 | 16 | 1/4 | 128 | 4088 | 128 | 263312 | 2147516416 | 547610944 | 0.25500 | 0.00390 | 175.9245 | 44.8603 | 0.6698 | 0.70 | 0.00 | 3.92 | 可探索 |
| D-137 | 128 | 16 | 1/2 | 32 | 4094 | 256 | 525872 | 2147516416 | 1079050000 | 0.50246 | 0.00098 | 175.9245 | 88.3958 | 0.6717 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-138 | 128 | 16 | 1/2 | 128 | 4088 | 256 | 524336 | 2147516416 | 1082188096 | 0.50393 | 0.00390 | 175.9245 | 88.6528 | 0.6698 | 0.70 | 0.01 | 1.98 | 需更低开销 |
| D-139 | 128 | 32 | 1/8 | 32 | 2047 | 64 | 66664 | 2147516416 | 275119888 | 0.12811 | 0.00098 | 175.9245 | 22.5378 | 0.3359 | 0.70 | 0.00 | 7.81 | 可探索 |
| D-140 | 128 | 32 | 1/8 | 128 | 2044 | 64 | 66472 | 2147516416 | 280617280 | 0.13067 | 0.00390 | 175.9245 | 22.9882 | 0.3349 | 0.70 | 0.00 | 7.65 | 可探索 |
| D-141 | 128 | 32 | 1/4 | 32 | 2047 | 128 | 132040 | 2147516416 | 542899984 | 0.25280 | 0.00098 | 175.9245 | 44.4744 | 0.3359 | 0.70 | 0.00 | 3.96 | 可探索 |
| D-142 | 128 | 32 | 1/4 | 128 | 2044 | 128 | 131656 | 2147516416 | 547610944 | 0.25500 | 0.00390 | 175.9245 | 44.8603 | 0.3349 | 0.70 | 0.00 | 3.92 | 可探索 |
| D-143 | 128 | 32 | 1/2 | 32 | 2047 | 256 | 262936 | 2147516416 | 1079050000 | 0.50246 | 0.00098 | 175.9245 | 88.3958 | 0.3359 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-144 | 128 | 32 | 1/2 | 128 | 2044 | 256 | 262168 | 2147516416 | 1082188096 | 0.50393 | 0.00390 | 175.9245 | 88.6528 | 0.3349 | 0.70 | 0.01 | 1.98 | 需更低开销 |
| D-145 | 256 | 8 | 1/8 | 32 | 8188 | 32 | 136384 | 2147516416 | 281280528 | 0.13098 | 0.00098 | 175.9245 | 23.0425 | 0.6731 | 0.35 | 0.00 | 7.63 | 可探索 |
| D-146 | 256 | 8 | 1/8 | 128 | 8176 | 32 | 136000 | 2147516416 | 286777920 | 0.13354 | 0.00390 | 175.9245 | 23.4928 | 0.6711 | 0.35 | 0.00 | 7.49 | 可探索 |
| D-147 | 256 | 8 | 1/4 | 32 | 8188 | 64 | 266560 | 2147516416 | 547880976 | 0.25512 | 0.00098 | 175.9245 | 44.8824 | 0.6731 | 0.35 | 0.00 | 3.92 | 可探索 |
| D-148 | 256 | 8 | 1/4 | 128 | 8176 | 64 | 265792 | 2147516416 | 552591936 | 0.25732 | 0.00390 | 175.9245 | 45.2683 | 0.6711 | 0.35 | 0.00 | 3.89 | 可探索 |
| D-149 | 256 | 8 | 1/2 | 32 | 8188 | 128 | 528064 | 2147516416 | 1083441168 | 0.50451 | 0.00098 | 175.9245 | 88.7555 | 0.6731 | 0.35 | 0.00 | 1.98 | 需更低开销 |
| D-150 | 256 | 8 | 1/2 | 128 | 8176 | 128 | 526528 | 2147516416 | 1086579264 | 0.50597 | 0.00390 | 175.9245 | 89.0126 | 0.6711 | 0.35 | 0.00 | 1.98 | 需更低开销 |
| D-151 | 256 | 16 | 1/8 | 32 | 4094 | 32 | 68192 | 2147516416 | 281280528 | 0.13098 | 0.00098 | 175.9245 | 23.0425 | 0.3365 | 0.35 | 0.00 | 7.63 | 可探索 |
| D-152 | 256 | 16 | 1/8 | 128 | 4088 | 32 | 68000 | 2147516416 | 286777920 | 0.13354 | 0.00390 | 175.9245 | 23.4928 | 0.3355 | 0.35 | 0.00 | 7.49 | 可探索 |
| D-153 | 256 | 16 | 1/4 | 32 | 4094 | 64 | 133280 | 2147516416 | 547880976 | 0.25512 | 0.00098 | 175.9245 | 44.8824 | 0.3365 | 0.35 | 0.00 | 3.92 | 可探索 |
| D-154 | 256 | 16 | 1/4 | 128 | 4088 | 64 | 132896 | 2147516416 | 552591936 | 0.25732 | 0.00390 | 175.9245 | 45.2683 | 0.3355 | 0.35 | 0.00 | 3.89 | 可探索 |
| D-155 | 256 | 16 | 1/2 | 32 | 4094 | 128 | 264032 | 2147516416 | 1083441168 | 0.50451 | 0.00098 | 175.9245 | 88.7555 | 0.3365 | 0.35 | 0.00 | 1.98 | 需更低开销 |
| D-156 | 256 | 16 | 1/2 | 128 | 4088 | 128 | 263264 | 2147516416 | 1086579264 | 0.50597 | 0.00390 | 175.9245 | 89.0126 | 0.3355 | 0.35 | 0.00 | 1.98 | 需更低开销 |
| D-157 | 256 | 32 | 1/8 | 32 | 2047 | 32 | 34096 | 2147516416 | 281280528 | 0.13098 | 0.00098 | 175.9245 | 23.0425 | 0.1683 | 0.35 | 0.00 | 7.63 | 可探索 |
| D-158 | 256 | 32 | 1/8 | 128 | 2044 | 32 | 34000 | 2147516416 | 286777920 | 0.13354 | 0.00390 | 175.9245 | 23.4928 | 0.1678 | 0.35 | 0.00 | 7.49 | 可探索 |
| D-159 | 256 | 32 | 1/4 | 32 | 2047 | 64 | 66640 | 2147516416 | 547880976 | 0.25512 | 0.00098 | 175.9245 | 44.8824 | 0.1683 | 0.35 | 0.00 | 3.92 | 可探索 |
| D-160 | 256 | 32 | 1/4 | 128 | 2044 | 64 | 66448 | 2147516416 | 552591936 | 0.25732 | 0.00390 | 175.9245 | 45.2683 | 0.1678 | 0.35 | 0.00 | 3.89 | 可探索 |
| D-161 | 256 | 32 | 1/2 | 32 | 2047 | 128 | 132016 | 2147516416 | 1083441168 | 0.50451 | 0.00098 | 175.9245 | 88.7555 | 0.1683 | 0.35 | 0.00 | 1.98 | 需更低开销 |
| D-162 | 256 | 32 | 1/2 | 128 | 2044 | 128 | 131632 | 2147516416 | 1086579264 | 0.50597 | 0.00390 | 175.9245 | 89.0126 | 0.1678 | 0.35 | 0.00 | 1.98 | 需更低开销 |

### D.4　N=131,072
| 场景 | B | Tq | ρ | tail | sparse tiles | maxK | 总选块/组/层 | dense pairs | retained上界 | f | tail占比 | dense TMAC | retained TMAC上界 | index GMAC | index MiB | list scratch MiB | 理想计算比 | 3倍核可赢? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-163 | 64 | 8 | 1/8 | 32 | 16380 | 256 | 2104656 | 8590000128 | 1081769616 | 0.12593 | 0.00049 | 703.6928 | 88.6186 | 10.7374 | 2.81 | 0.01 | 7.94 | 可探索 |
| D-164 | 64 | 8 | 1/8 | 128 | 16368 | 256 | 2101584 | 8590000128 | 1092772032 | 0.12721 | 0.00195 | 703.6928 | 89.5199 | 10.7217 | 2.81 | 0.01 | 7.86 | 可探索 |
| D-165 | 64 | 8 | 1/4 | 32 | 16380 | 512 | 4200592 | 8590000128 | 2154888848 | 0.25086 | 0.00049 | 703.6928 | 176.5285 | 10.7374 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-166 | 64 | 8 | 1/4 | 128 | 16368 | 512 | 4194448 | 8590000128 | 2164318400 | 0.25196 | 0.00195 | 703.6928 | 177.3010 | 10.7217 | 2.81 | 0.02 | 3.97 | 可探索 |
| D-167 | 64 | 8 | 1/2 | 32 | 16380 | 1024 | 8392752 | 8590000128 | 4301274768 | 0.50073 | 0.00049 | 703.6928 | 352.3604 | 10.7374 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-168 | 64 | 8 | 1/2 | 128 | 16368 | 1023 | 8380464 | 8590000128 | 4307558592 | 0.50146 | 0.00195 | 703.6928 | 352.8752 | 10.7217 | 2.81 | 0.03 | 1.99 | 需更低开销 |
| D-169 | 64 | 16 | 1/8 | 32 | 8190 | 256 | 1052328 | 8590000128 | 1081769616 | 0.12593 | 0.00049 | 703.6928 | 88.6186 | 5.3687 | 2.81 | 0.01 | 7.94 | 可探索 |
| D-170 | 64 | 16 | 1/8 | 128 | 8184 | 256 | 1050792 | 8590000128 | 1092772032 | 0.12721 | 0.00195 | 703.6928 | 89.5199 | 5.3608 | 2.81 | 0.01 | 7.86 | 可探索 |
| D-171 | 64 | 16 | 1/4 | 32 | 8190 | 512 | 2100296 | 8590000128 | 2154888848 | 0.25086 | 0.00049 | 703.6928 | 176.5285 | 5.3687 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-172 | 64 | 16 | 1/4 | 128 | 8184 | 512 | 2097224 | 8590000128 | 2164318400 | 0.25196 | 0.00195 | 703.6928 | 177.3010 | 5.3608 | 2.81 | 0.02 | 3.97 | 可探索 |
| D-173 | 64 | 16 | 1/2 | 32 | 8190 | 1024 | 4196376 | 8590000128 | 4301274768 | 0.50073 | 0.00049 | 703.6928 | 352.3604 | 5.3687 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-174 | 64 | 16 | 1/2 | 128 | 8184 | 1023 | 4190232 | 8590000128 | 4307558592 | 0.50146 | 0.00195 | 703.6928 | 352.8752 | 5.3608 | 2.81 | 0.03 | 1.99 | 需更低开销 |
| D-175 | 64 | 32 | 1/8 | 32 | 4095 | 256 | 526164 | 8590000128 | 1081769616 | 0.12593 | 0.00049 | 703.6928 | 88.6186 | 2.6844 | 2.81 | 0.01 | 7.94 | 可探索 |
| D-176 | 64 | 32 | 1/8 | 128 | 4092 | 256 | 525396 | 8590000128 | 1092772032 | 0.12721 | 0.00195 | 703.6928 | 89.5199 | 2.6804 | 2.81 | 0.01 | 7.86 | 可探索 |
| D-177 | 64 | 32 | 1/4 | 32 | 4095 | 512 | 1050148 | 8590000128 | 2154888848 | 0.25086 | 0.00049 | 703.6928 | 176.5285 | 2.6844 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-178 | 64 | 32 | 1/4 | 128 | 4092 | 512 | 1048612 | 8590000128 | 2164318400 | 0.25196 | 0.00195 | 703.6928 | 177.3010 | 2.6804 | 2.81 | 0.02 | 3.97 | 可探索 |
| D-179 | 64 | 32 | 1/2 | 32 | 4095 | 1024 | 2098188 | 8590000128 | 4301274768 | 0.50073 | 0.00049 | 703.6928 | 352.3604 | 2.6844 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-180 | 64 | 32 | 1/2 | 128 | 4092 | 1023 | 2095116 | 8590000128 | 4307558592 | 0.50146 | 0.00195 | 703.6928 | 352.8752 | 2.6804 | 2.81 | 0.03 | 1.99 | 需更低开销 |
| D-181 | 128 | 8 | 1/8 | 32 | 16380 | 128 | 1056928 | 8590000128 | 1086455568 | 0.12648 | 0.00049 | 703.6928 | 89.0024 | 5.3713 | 1.41 | 0.00 | 7.91 | 可探索 |
| D-182 | 128 | 8 | 1/8 | 128 | 16368 | 128 | 1055392 | 8590000128 | 1097457984 | 0.12776 | 0.00195 | 703.6928 | 89.9038 | 5.3635 | 1.41 | 0.00 | 7.83 | 可探索 |
| D-183 | 128 | 8 | 1/4 | 32 | 16380 | 256 | 2104608 | 8590000128 | 2159279888 | 0.25137 | 0.00049 | 703.6928 | 176.8882 | 5.3713 | 1.41 | 0.01 | 3.98 | 可探索 |
| D-184 | 128 | 8 | 1/4 | 128 | 16368 | 256 | 2101536 | 8590000128 | 2168709440 | 0.25247 | 0.00195 | 703.6928 | 177.6607 | 5.3635 | 1.41 | 0.01 | 3.96 | 可探索 |
| D-185 | 128 | 8 | 1/2 | 32 | 16380 | 512 | 4200544 | 8590000128 | 4305518352 | 0.50122 | 0.00049 | 703.6928 | 352.7081 | 5.3713 | 1.41 | 0.02 | 2.00 | 需更低开销 |
| D-186 | 128 | 8 | 1/2 | 128 | 16368 | 512 | 4194400 | 8590000128 | 4311802176 | 0.50196 | 0.00195 | 703.6928 | 353.2228 | 5.3635 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-187 | 128 | 16 | 1/8 | 32 | 8190 | 128 | 528464 | 8590000128 | 1086455568 | 0.12648 | 0.00049 | 703.6928 | 89.0024 | 2.6857 | 1.41 | 0.00 | 7.91 | 可探索 |
| D-188 | 128 | 16 | 1/8 | 128 | 8184 | 128 | 527696 | 8590000128 | 1097457984 | 0.12776 | 0.00195 | 703.6928 | 89.9038 | 2.6817 | 1.41 | 0.00 | 7.83 | 可探索 |
| D-189 | 128 | 16 | 1/4 | 32 | 8190 | 256 | 1052304 | 8590000128 | 2159279888 | 0.25137 | 0.00049 | 703.6928 | 176.8882 | 2.6857 | 1.41 | 0.01 | 3.98 | 可探索 |
| D-190 | 128 | 16 | 1/4 | 128 | 8184 | 256 | 1050768 | 8590000128 | 2168709440 | 0.25247 | 0.00195 | 703.6928 | 177.6607 | 2.6817 | 1.41 | 0.01 | 3.96 | 可探索 |
| D-191 | 128 | 16 | 1/2 | 32 | 8190 | 512 | 2100272 | 8590000128 | 4305518352 | 0.50122 | 0.00049 | 703.6928 | 352.7081 | 2.6857 | 1.41 | 0.02 | 2.00 | 需更低开销 |
| D-192 | 128 | 16 | 1/2 | 128 | 8184 | 512 | 2097200 | 8590000128 | 4311802176 | 0.50196 | 0.00195 | 703.6928 | 353.2228 | 2.6817 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-193 | 128 | 32 | 1/8 | 32 | 4095 | 128 | 264232 | 8590000128 | 1086455568 | 0.12648 | 0.00049 | 703.6928 | 89.0024 | 1.3428 | 1.41 | 0.00 | 7.91 | 可探索 |
| D-194 | 128 | 32 | 1/8 | 128 | 4092 | 128 | 263848 | 8590000128 | 1097457984 | 0.12776 | 0.00195 | 703.6928 | 89.9038 | 1.3409 | 1.41 | 0.00 | 7.83 | 可探索 |
| D-195 | 128 | 32 | 1/4 | 32 | 4095 | 256 | 526152 | 8590000128 | 2159279888 | 0.25137 | 0.00049 | 703.6928 | 176.8882 | 1.3428 | 1.41 | 0.01 | 3.98 | 可探索 |
| D-196 | 128 | 32 | 1/4 | 128 | 4092 | 256 | 525384 | 8590000128 | 2168709440 | 0.25247 | 0.00195 | 703.6928 | 177.6607 | 1.3409 | 1.41 | 0.01 | 3.96 | 可探索 |
| D-197 | 128 | 32 | 1/2 | 32 | 4095 | 512 | 1050136 | 8590000128 | 4305518352 | 0.50122 | 0.00049 | 703.6928 | 352.7081 | 1.3428 | 1.41 | 0.02 | 2.00 | 需更低开销 |
| D-198 | 128 | 32 | 1/2 | 128 | 4092 | 512 | 1048600 | 8590000128 | 4311802176 | 0.50196 | 0.00195 | 703.6928 | 353.2228 | 1.3409 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-199 | 256 | 8 | 1/8 | 32 | 16380 | 64 | 533568 | 8590000128 | 1096810512 | 0.12768 | 0.00049 | 703.6928 | 89.8507 | 2.6883 | 0.70 | 0.00 | 7.83 | 可探索 |
| D-200 | 256 | 8 | 1/8 | 128 | 16368 | 64 | 532800 | 8590000128 | 1107812928 | 0.12897 | 0.00195 | 703.6928 | 90.7520 | 2.6844 | 0.70 | 0.00 | 7.75 | 可探索 |
| D-201 | 256 | 8 | 1/4 | 32 | 16380 | 128 | 1056832 | 8590000128 | 2168455184 | 0.25244 | 0.00049 | 703.6928 | 177.6398 | 2.6883 | 0.70 | 0.00 | 3.96 | 可探索 |
| D-202 | 256 | 8 | 1/4 | 128 | 16368 | 128 | 1055296 | 8590000128 | 2177884736 | 0.25354 | 0.00195 | 703.6928 | 178.4123 | 2.6844 | 0.70 | 0.00 | 3.94 | 可探索 |
| D-203 | 256 | 8 | 1/2 | 32 | 16380 | 256 | 2104512 | 8590000128 | 4314103824 | 0.50222 | 0.00049 | 703.6928 | 353.4114 | 2.6883 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-204 | 256 | 8 | 1/2 | 128 | 16368 | 256 | 2101440 | 8590000128 | 4320387648 | 0.50296 | 0.00195 | 703.6928 | 353.9262 | 2.6844 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-205 | 256 | 16 | 1/8 | 32 | 8190 | 64 | 266784 | 8590000128 | 1096810512 | 0.12768 | 0.00049 | 703.6928 | 89.8507 | 1.3441 | 0.70 | 0.00 | 7.83 | 可探索 |
| D-206 | 256 | 16 | 1/8 | 128 | 8184 | 64 | 266400 | 8590000128 | 1107812928 | 0.12897 | 0.00195 | 703.6928 | 90.7520 | 1.3422 | 0.70 | 0.00 | 7.75 | 可探索 |
| D-207 | 256 | 16 | 1/4 | 32 | 8190 | 128 | 528416 | 8590000128 | 2168455184 | 0.25244 | 0.00049 | 703.6928 | 177.6398 | 1.3441 | 0.70 | 0.00 | 3.96 | 可探索 |
| D-208 | 256 | 16 | 1/4 | 128 | 8184 | 128 | 527648 | 8590000128 | 2177884736 | 0.25354 | 0.00195 | 703.6928 | 178.4123 | 1.3422 | 0.70 | 0.00 | 3.94 | 可探索 |
| D-209 | 256 | 16 | 1/2 | 32 | 8190 | 256 | 1052256 | 8590000128 | 4314103824 | 0.50222 | 0.00049 | 703.6928 | 353.4114 | 1.3441 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-210 | 256 | 16 | 1/2 | 128 | 8184 | 256 | 1050720 | 8590000128 | 4320387648 | 0.50296 | 0.00195 | 703.6928 | 353.9262 | 1.3422 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-211 | 256 | 32 | 1/8 | 32 | 4095 | 64 | 133392 | 8590000128 | 1096810512 | 0.12768 | 0.00049 | 703.6928 | 89.8507 | 0.6721 | 0.70 | 0.00 | 7.83 | 可探索 |
| D-212 | 256 | 32 | 1/8 | 128 | 4092 | 64 | 133200 | 8590000128 | 1107812928 | 0.12897 | 0.00195 | 703.6928 | 90.7520 | 0.6711 | 0.70 | 0.00 | 7.75 | 可探索 |
| D-213 | 256 | 32 | 1/4 | 32 | 4095 | 128 | 264208 | 8590000128 | 2168455184 | 0.25244 | 0.00049 | 703.6928 | 177.6398 | 0.6721 | 0.70 | 0.00 | 3.96 | 可探索 |
| D-214 | 256 | 32 | 1/4 | 128 | 4092 | 128 | 263824 | 8590000128 | 2177884736 | 0.25354 | 0.00195 | 703.6928 | 178.4123 | 0.6711 | 0.70 | 0.00 | 3.94 | 可探索 |
| D-215 | 256 | 32 | 1/2 | 32 | 4095 | 256 | 526128 | 8590000128 | 4314103824 | 0.50222 | 0.00049 | 703.6928 | 353.4114 | 0.6721 | 0.70 | 0.01 | 1.99 | 需更低开销 |
| D-216 | 256 | 32 | 1/2 | 128 | 4092 | 256 | 525360 | 8590000128 | 4320387648 | 0.50296 | 0.00195 | 703.6928 | 353.9262 | 0.6711 | 0.70 | 0.01 | 1.99 | 需更低开销 |

### D.5　N=262,144
| 场景 | B | Tq | ρ | tail | sparse tiles | maxK | 总选块/组/层 | dense pairs | retained上界 | f | tail占比 | dense TMAC | retained TMAC上界 | index GMAC | index MiB | list scratch MiB | 理想计算比 | 3倍核可赢? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-217 | 64 | 8 | 1/8 | 32 | 32764 | 512 | 8403280 | 34359869440 | 4310859408 | 0.12546 | 0.00024 | 2814.7605 | 353.1456 | 42.9497 | 5.62 | 0.02 | 7.97 | 可探索 |
| D-218 | 64 | 8 | 1/8 | 128 | 32752 | 512 | 8397136 | 34359869440 | 4332871872 | 0.12610 | 0.00098 | 2814.7605 | 354.9489 | 42.9182 | 5.62 | 0.02 | 7.93 | 可探索 |
| D-219 | 64 | 8 | 1/4 | 32 | 32764 | 1024 | 16789648 | 34359869440 | 8604679824 | 0.25043 | 0.00024 | 2814.7605 | 704.8954 | 42.9497 | 5.62 | 0.03 | 3.99 | 可探索 |
| D-220 | 64 | 8 | 1/4 | 128 | 32752 | 1024 | 16777360 | 34359869440 | 8623546560 | 0.25098 | 0.00098 | 2814.7605 | 706.4409 | 42.9182 | 5.62 | 0.03 | 3.98 | 可探索 |
| D-221 | 64 | 8 | 1/2 | 32 | 32764 | 1024 | 25169968 | 34359869440 | 12895403664 | 0.37530 | 0.00024 | 2814.7605 | 1056.3915 | 42.9497 | 5.62 | 0.03 | 2.66 | 需更低开销 |
| D-222 | 64 | 8 | 1/2 | 128 | 32752 | 1024 | 25157680 | 34359869440 | 12914270400 | 0.37585 | 0.00098 | 2814.7605 | 1057.9370 | 42.9182 | 5.62 | 0.03 | 2.66 | 需更低开销 |
| D-223 | 64 | 16 | 1/8 | 32 | 16382 | 512 | 4201640 | 34359869440 | 4310859408 | 0.12546 | 0.00024 | 2814.7605 | 353.1456 | 21.4748 | 5.62 | 0.02 | 7.97 | 可探索 |
| D-224 | 64 | 16 | 1/8 | 128 | 16376 | 512 | 4198568 | 34359869440 | 4332871872 | 0.12610 | 0.00098 | 2814.7605 | 354.9489 | 21.4591 | 5.62 | 0.02 | 7.93 | 可探索 |
| D-225 | 64 | 16 | 1/4 | 32 | 16382 | 1024 | 8394824 | 34359869440 | 8604679824 | 0.25043 | 0.00024 | 2814.7605 | 704.8954 | 21.4748 | 5.62 | 0.03 | 3.99 | 可探索 |
| D-226 | 64 | 16 | 1/4 | 128 | 16376 | 1024 | 8388680 | 34359869440 | 8623546560 | 0.25098 | 0.00098 | 2814.7605 | 706.4409 | 21.4591 | 5.62 | 0.03 | 3.98 | 可探索 |
| D-227 | 64 | 16 | 1/2 | 32 | 16382 | 1024 | 12584984 | 34359869440 | 12895403664 | 0.37530 | 0.00024 | 2814.7605 | 1056.3915 | 21.4748 | 5.62 | 0.03 | 2.66 | 需更低开销 |
| D-228 | 64 | 16 | 1/2 | 128 | 16376 | 1024 | 12578840 | 34359869440 | 12914270400 | 0.37585 | 0.00098 | 2814.7605 | 1057.9370 | 21.4591 | 5.62 | 0.03 | 2.66 | 需更低开销 |
| D-229 | 64 | 32 | 1/8 | 32 | 8191 | 512 | 2100820 | 34359869440 | 4310859408 | 0.12546 | 0.00024 | 2814.7605 | 353.1456 | 10.7374 | 5.62 | 0.02 | 7.97 | 可探索 |
| D-230 | 64 | 32 | 1/8 | 128 | 8188 | 512 | 2099284 | 34359869440 | 4332871872 | 0.12610 | 0.00098 | 2814.7605 | 354.9489 | 10.7296 | 5.62 | 0.02 | 7.93 | 可探索 |
| D-231 | 64 | 32 | 1/4 | 32 | 8191 | 1024 | 4197412 | 34359869440 | 8604679824 | 0.25043 | 0.00024 | 2814.7605 | 704.8954 | 10.7374 | 5.62 | 0.03 | 3.99 | 可探索 |
| D-232 | 64 | 32 | 1/4 | 128 | 8188 | 1024 | 4194340 | 34359869440 | 8623546560 | 0.25098 | 0.00098 | 2814.7605 | 706.4409 | 10.7296 | 5.62 | 0.03 | 3.98 | 可探索 |
| D-233 | 64 | 32 | 1/2 | 32 | 8191 | 1024 | 6292492 | 34359869440 | 12895403664 | 0.37530 | 0.00024 | 2814.7605 | 1056.3915 | 10.7374 | 5.62 | 0.03 | 2.66 | 需更低开销 |
| D-234 | 64 | 32 | 1/2 | 128 | 8188 | 1024 | 6289420 | 34359869440 | 12914270400 | 0.37585 | 0.00098 | 2814.7605 | 1057.9370 | 10.7296 | 5.62 | 0.03 | 2.66 | 需更低开销 |
| D-235 | 128 | 8 | 1/8 | 32 | 32764 | 256 | 4210336 | 34359869440 | 4319739664 | 0.12572 | 0.00024 | 2814.7605 | 353.8731 | 21.4801 | 2.81 | 0.01 | 7.95 | 可探索 |
| D-236 | 128 | 8 | 1/8 | 128 | 32752 | 256 | 4207264 | 34359869440 | 4341752128 | 0.12636 | 0.00098 | 2814.7605 | 355.6763 | 21.4644 | 2.81 | 0.01 | 7.91 | 可探索 |
| D-237 | 128 | 8 | 1/4 | 32 | 32764 | 512 | 8403232 | 34359869440 | 8613265168 | 0.25068 | 0.00024 | 2814.7605 | 705.5987 | 21.4801 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-238 | 128 | 8 | 1/4 | 128 | 32752 | 512 | 8397088 | 34359869440 | 8632131904 | 0.25123 | 0.00098 | 2814.7605 | 707.1442 | 21.4644 | 2.81 | 0.02 | 3.98 | 可探索 |
| D-239 | 128 | 8 | 1/2 | 32 | 32764 | 1024 | 16789600 | 34359869440 | 17200906000 | 0.50061 | 0.00024 | 2814.7605 | 1409.0982 | 21.4801 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-240 | 128 | 8 | 1/2 | 128 | 32752 | 1024 | 16777312 | 34359869440 | 17213481280 | 0.50098 | 0.00098 | 2814.7605 | 1410.1284 | 21.4644 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-241 | 128 | 16 | 1/8 | 32 | 16382 | 256 | 2105168 | 34359869440 | 4319739664 | 0.12572 | 0.00024 | 2814.7605 | 353.8731 | 10.7400 | 2.81 | 0.01 | 7.95 | 可探索 |
| D-242 | 128 | 16 | 1/8 | 128 | 16376 | 256 | 2103632 | 34359869440 | 4341752128 | 0.12636 | 0.00098 | 2814.7605 | 355.6763 | 10.7322 | 2.81 | 0.01 | 7.91 | 可探索 |
| D-243 | 128 | 16 | 1/4 | 32 | 16382 | 512 | 4201616 | 34359869440 | 8613265168 | 0.25068 | 0.00024 | 2814.7605 | 705.5987 | 10.7400 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-244 | 128 | 16 | 1/4 | 128 | 16376 | 512 | 4198544 | 34359869440 | 8632131904 | 0.25123 | 0.00098 | 2814.7605 | 707.1442 | 10.7322 | 2.81 | 0.02 | 3.98 | 可探索 |
| D-245 | 128 | 16 | 1/2 | 32 | 16382 | 1024 | 8394800 | 34359869440 | 17200906000 | 0.50061 | 0.00024 | 2814.7605 | 1409.0982 | 10.7400 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-246 | 128 | 16 | 1/2 | 128 | 16376 | 1024 | 8388656 | 34359869440 | 17213481280 | 0.50098 | 0.00098 | 2814.7605 | 1410.1284 | 10.7322 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-247 | 128 | 32 | 1/8 | 32 | 8191 | 256 | 1052584 | 34359869440 | 4319739664 | 0.12572 | 0.00024 | 2814.7605 | 353.8731 | 5.3700 | 2.81 | 0.01 | 7.95 | 可探索 |
| D-248 | 128 | 32 | 1/8 | 128 | 8188 | 256 | 1051816 | 34359869440 | 4341752128 | 0.12636 | 0.00098 | 2814.7605 | 355.6763 | 5.3661 | 2.81 | 0.01 | 7.91 | 可探索 |
| D-249 | 128 | 32 | 1/4 | 32 | 8191 | 512 | 2100808 | 34359869440 | 8613265168 | 0.25068 | 0.00024 | 2814.7605 | 705.5987 | 5.3700 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-250 | 128 | 32 | 1/4 | 128 | 8188 | 512 | 2099272 | 34359869440 | 8632131904 | 0.25123 | 0.00098 | 2814.7605 | 707.1442 | 5.3661 | 2.81 | 0.02 | 3.98 | 可探索 |
| D-251 | 128 | 32 | 1/2 | 32 | 8191 | 1024 | 4197400 | 34359869440 | 17200906000 | 0.50061 | 0.00024 | 2814.7605 | 1409.0982 | 5.3700 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-252 | 128 | 32 | 1/2 | 128 | 8188 | 1024 | 4194328 | 34359869440 | 17213481280 | 0.50098 | 0.00098 | 2814.7605 | 1410.1284 | 5.3661 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-253 | 256 | 8 | 1/8 | 32 | 32764 | 128 | 2114368 | 34359869440 | 4338483216 | 0.12627 | 0.00024 | 2814.7605 | 355.4085 | 10.7453 | 1.41 | 0.00 | 7.92 | 可探索 |
| D-254 | 256 | 8 | 1/8 | 128 | 32752 | 128 | 2112832 | 34359869440 | 4360495680 | 0.12691 | 0.00098 | 2814.7605 | 357.2118 | 10.7374 | 1.41 | 0.00 | 7.88 | 可探索 |
| D-255 | 256 | 8 | 1/4 | 32 | 32764 | 256 | 4210240 | 34359869440 | 8630829072 | 0.25119 | 0.00024 | 2814.7605 | 707.0375 | 10.7453 | 1.41 | 0.01 | 3.98 | 可探索 |
| D-256 | 256 | 8 | 1/4 | 128 | 32752 | 256 | 4207168 | 34359869440 | 8649695808 | 0.25174 | 0.00098 | 2814.7605 | 708.5831 | 10.7374 | 1.41 | 0.01 | 3.97 | 可探索 |
| D-257 | 256 | 8 | 1/2 | 32 | 32764 | 512 | 8403136 | 34359869440 | 17217880080 | 0.50110 | 0.00024 | 2814.7605 | 1410.4887 | 10.7453 | 1.41 | 0.02 | 2.00 | 需更低开销 |
| D-258 | 256 | 8 | 1/2 | 128 | 32752 | 512 | 8396992 | 34359869440 | 17230455360 | 0.50147 | 0.00098 | 2814.7605 | 1411.5189 | 10.7374 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-259 | 256 | 16 | 1/8 | 32 | 16382 | 128 | 1057184 | 34359869440 | 4338483216 | 0.12627 | 0.00024 | 2814.7605 | 355.4085 | 5.3726 | 1.41 | 0.00 | 7.92 | 可探索 |
| D-260 | 256 | 16 | 1/8 | 128 | 16376 | 128 | 1056416 | 34359869440 | 4360495680 | 0.12691 | 0.00098 | 2814.7605 | 357.2118 | 5.3687 | 1.41 | 0.00 | 7.88 | 可探索 |
| D-261 | 256 | 16 | 1/4 | 32 | 16382 | 256 | 2105120 | 34359869440 | 8630829072 | 0.25119 | 0.00024 | 2814.7605 | 707.0375 | 5.3726 | 1.41 | 0.01 | 3.98 | 可探索 |
| D-262 | 256 | 16 | 1/4 | 128 | 16376 | 256 | 2103584 | 34359869440 | 8649695808 | 0.25174 | 0.00098 | 2814.7605 | 708.5831 | 5.3687 | 1.41 | 0.01 | 3.97 | 可探索 |
| D-263 | 256 | 16 | 1/2 | 32 | 16382 | 512 | 4201568 | 34359869440 | 17217880080 | 0.50110 | 0.00024 | 2814.7605 | 1410.4887 | 5.3726 | 1.41 | 0.02 | 2.00 | 需更低开销 |
| D-264 | 256 | 16 | 1/2 | 128 | 16376 | 512 | 4198496 | 34359869440 | 17230455360 | 0.50147 | 0.00098 | 2814.7605 | 1411.5189 | 5.3687 | 1.41 | 0.02 | 1.99 | 需更低开销 |
| D-265 | 256 | 32 | 1/8 | 32 | 8191 | 128 | 528592 | 34359869440 | 4338483216 | 0.12627 | 0.00024 | 2814.7605 | 355.4085 | 2.6863 | 1.41 | 0.00 | 7.92 | 可探索 |
| D-266 | 256 | 32 | 1/8 | 128 | 8188 | 128 | 528208 | 34359869440 | 4360495680 | 0.12691 | 0.00098 | 2814.7605 | 357.2118 | 2.6844 | 1.41 | 0.00 | 7.88 | 可探索 |
| D-267 | 256 | 32 | 1/4 | 32 | 8191 | 256 | 1052560 | 34359869440 | 8630829072 | 0.25119 | 0.00024 | 2814.7605 | 707.0375 | 2.6863 | 1.41 | 0.01 | 3.98 | 可探索 |
| D-268 | 256 | 32 | 1/4 | 128 | 8188 | 256 | 1051792 | 34359869440 | 8649695808 | 0.25174 | 0.00098 | 2814.7605 | 708.5831 | 2.6844 | 1.41 | 0.01 | 3.97 | 可探索 |
| D-269 | 256 | 32 | 1/2 | 32 | 8191 | 512 | 2100784 | 34359869440 | 17217880080 | 0.50110 | 0.00024 | 2814.7605 | 1410.4887 | 2.6863 | 1.41 | 0.02 | 2.00 | 需更低开销 |
| D-270 | 256 | 32 | 1/2 | 128 | 8188 | 512 | 2099248 | 34359869440 | 17230455360 | 0.50147 | 0.00098 | 2814.7605 | 1411.5189 | 2.6844 | 1.41 | 0.02 | 1.99 | 需更低开销 |

### D.6　N=524,288
| 场景 | B | Tq | ρ | tail | sparse tiles | maxK | 总选块/组/层 | dense pairs | retained上界 | f | tail占比 | dense TMAC | retained TMAC上界 | index GMAC | index MiB | list scratch MiB | 理想计算比 | 3倍核可赢? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-271 | 64 | 8 | 1/8 | 32 | 65532 | 1024 | 33583440 | 137439215616 | 17211489936 | 0.12523 | 0.00012 | 11259.0205 | 1409.9653 | 171.7987 | 11.25 | 0.03 | 7.99 | 可探索 |
| D-272 | 64 | 8 | 1/8 | 128 | 65520 | 1024 | 33571152 | 137439215616 | 17255522496 | 0.12555 | 0.00049 | 11259.0205 | 1413.5724 | 171.7358 | 11.25 | 0.03 | 7.96 | 可探索 |
| D-273 | 64 | 8 | 1/4 | 32 | 65532 | 1024 | 50344080 | 137439215616 | 25792937616 | 0.18767 | 0.00012 | 11259.0205 | 2112.9574 | 171.7987 | 11.25 | 0.03 | 5.33 | 可探索 |
| D-274 | 64 | 8 | 1/4 | 128 | 65520 | 1024 | 50331792 | 137439215616 | 25836970176 | 0.18799 | 0.00049 | 11259.0205 | 2116.5646 | 171.7358 | 11.25 | 0.03 | 5.32 | 可探索 |
| D-275 | 64 | 8 | 1/2 | 32 | 65532 | 1024 | 58724400 | 137439215616 | 30083661456 | 0.21889 | 0.00012 | 11259.0205 | 2464.4535 | 171.7987 | 11.25 | 0.03 | 4.57 | 可探索 |
| D-276 | 64 | 8 | 1/2 | 128 | 65520 | 1024 | 58712112 | 137439215616 | 30127694016 | 0.21921 | 0.00049 | 11259.0205 | 2468.0607 | 171.7358 | 11.25 | 0.03 | 4.56 | 可探索 |
| D-277 | 64 | 16 | 1/8 | 32 | 32766 | 1024 | 16791720 | 137439215616 | 17211489936 | 0.12523 | 0.00012 | 11259.0205 | 1409.9653 | 85.8993 | 11.25 | 0.03 | 7.99 | 可探索 |
| D-278 | 64 | 16 | 1/8 | 128 | 32760 | 1024 | 16785576 | 137439215616 | 17255522496 | 0.12555 | 0.00049 | 11259.0205 | 1413.5724 | 85.8679 | 11.25 | 0.03 | 7.96 | 可探索 |
| D-279 | 64 | 16 | 1/4 | 32 | 32766 | 1024 | 25172040 | 137439215616 | 25792937616 | 0.18767 | 0.00012 | 11259.0205 | 2112.9574 | 85.8993 | 11.25 | 0.03 | 5.33 | 可探索 |
| D-280 | 64 | 16 | 1/4 | 128 | 32760 | 1024 | 25165896 | 137439215616 | 25836970176 | 0.18799 | 0.00049 | 11259.0205 | 2116.5646 | 85.8679 | 11.25 | 0.03 | 5.32 | 可探索 |
| D-281 | 64 | 16 | 1/2 | 32 | 32766 | 1024 | 29362200 | 137439215616 | 30083661456 | 0.21889 | 0.00012 | 11259.0205 | 2464.4535 | 85.8993 | 11.25 | 0.03 | 4.57 | 可探索 |
| D-282 | 64 | 16 | 1/2 | 128 | 32760 | 1024 | 29356056 | 137439215616 | 30127694016 | 0.21921 | 0.00049 | 11259.0205 | 2468.0607 | 85.8679 | 11.25 | 0.03 | 4.56 | 可探索 |
| D-283 | 64 | 32 | 1/8 | 32 | 16383 | 1024 | 8395860 | 137439215616 | 17211489936 | 0.12523 | 0.00012 | 11259.0205 | 1409.9653 | 42.9497 | 11.25 | 0.03 | 7.99 | 可探索 |
| D-284 | 64 | 32 | 1/8 | 128 | 16380 | 1024 | 8392788 | 137439215616 | 17255522496 | 0.12555 | 0.00049 | 11259.0205 | 1413.5724 | 42.9339 | 11.25 | 0.03 | 7.96 | 可探索 |
| D-285 | 64 | 32 | 1/4 | 32 | 16383 | 1024 | 12586020 | 137439215616 | 25792937616 | 0.18767 | 0.00012 | 11259.0205 | 2112.9574 | 42.9497 | 11.25 | 0.03 | 5.33 | 可探索 |
| D-286 | 64 | 32 | 1/4 | 128 | 16380 | 1024 | 12582948 | 137439215616 | 25836970176 | 0.18799 | 0.00049 | 11259.0205 | 2116.5646 | 42.9339 | 11.25 | 0.03 | 5.32 | 可探索 |
| D-287 | 64 | 32 | 1/2 | 32 | 16383 | 1024 | 14681100 | 137439215616 | 30083661456 | 0.21889 | 0.00012 | 11259.0205 | 2464.4535 | 42.9497 | 11.25 | 0.03 | 4.57 | 可探索 |
| D-288 | 64 | 32 | 1/2 | 128 | 16380 | 1024 | 14678028 | 137439215616 | 30127694016 | 0.21921 | 0.00049 | 11259.0205 | 2468.0607 | 42.9339 | 11.25 | 0.03 | 4.56 | 可探索 |
| D-289 | 128 | 8 | 1/8 | 32 | 65532 | 512 | 16808608 | 137439215616 | 17228758800 | 0.12536 | 0.00012 | 11259.0205 | 1411.3799 | 85.9098 | 5.62 | 0.02 | 7.98 | 可探索 |
| D-290 | 128 | 8 | 1/8 | 128 | 65520 | 512 | 16802464 | 137439215616 | 17272791360 | 0.12568 | 0.00049 | 11259.0205 | 1414.9871 | 85.8784 | 5.62 | 0.02 | 7.96 | 可探索 |
| D-291 | 128 | 8 | 1/4 | 32 | 65532 | 1024 | 33583392 | 137439215616 | 34406137616 | 0.25034 | 0.00012 | 11259.0205 | 2818.5508 | 85.9098 | 5.62 | 0.03 | 3.99 | 可探索 |
| D-292 | 128 | 8 | 1/4 | 128 | 65520 | 1024 | 33571104 | 137439215616 | 34443878720 | 0.25061 | 0.00049 | 11259.0205 | 2821.6425 | 85.8784 | 5.62 | 0.03 | 3.99 | 可探索 |
| D-293 | 128 | 8 | 1/2 | 32 | 65532 | 1024 | 50344032 | 137439215616 | 51569032976 | 0.37521 | 0.00012 | 11259.0205 | 4224.5352 | 85.9098 | 5.62 | 0.03 | 2.67 | 需更低开销 |
| D-294 | 128 | 8 | 1/2 | 128 | 65520 | 1024 | 50331744 | 137439215616 | 51606774080 | 0.37549 | 0.00049 | 11259.0205 | 4227.6269 | 85.8784 | 5.62 | 0.03 | 2.66 | 需更低开销 |
| D-295 | 128 | 16 | 1/8 | 32 | 32766 | 512 | 8404304 | 137439215616 | 17228758800 | 0.12536 | 0.00012 | 11259.0205 | 1411.3799 | 42.9549 | 5.62 | 0.02 | 7.98 | 可探索 |
| D-296 | 128 | 16 | 1/8 | 128 | 32760 | 512 | 8401232 | 137439215616 | 17272791360 | 0.12568 | 0.00049 | 11259.0205 | 1414.9871 | 42.9392 | 5.62 | 0.02 | 7.96 | 可探索 |
| D-297 | 128 | 16 | 1/4 | 32 | 32766 | 1024 | 16791696 | 137439215616 | 34406137616 | 0.25034 | 0.00012 | 11259.0205 | 2818.5508 | 42.9549 | 5.62 | 0.03 | 3.99 | 可探索 |
| D-298 | 128 | 16 | 1/4 | 128 | 32760 | 1024 | 16785552 | 137439215616 | 34443878720 | 0.25061 | 0.00049 | 11259.0205 | 2821.6425 | 42.9392 | 5.62 | 0.03 | 3.99 | 可探索 |
| D-299 | 128 | 16 | 1/2 | 32 | 32766 | 1024 | 25172016 | 137439215616 | 51569032976 | 0.37521 | 0.00012 | 11259.0205 | 4224.5352 | 42.9549 | 5.62 | 0.03 | 2.67 | 需更低开销 |
| D-300 | 128 | 16 | 1/2 | 128 | 32760 | 1024 | 25165872 | 137439215616 | 51606774080 | 0.37549 | 0.00049 | 11259.0205 | 4227.6269 | 42.9392 | 5.62 | 0.03 | 2.66 | 需更低开销 |
| D-301 | 128 | 32 | 1/8 | 32 | 16383 | 512 | 4202152 | 137439215616 | 17228758800 | 0.12536 | 0.00012 | 11259.0205 | 1411.3799 | 21.4775 | 5.62 | 0.02 | 7.98 | 可探索 |
| D-302 | 128 | 32 | 1/8 | 128 | 16380 | 512 | 4200616 | 137439215616 | 17272791360 | 0.12568 | 0.00049 | 11259.0205 | 1414.9871 | 21.4696 | 5.62 | 0.02 | 7.96 | 可探索 |
| D-303 | 128 | 32 | 1/4 | 32 | 16383 | 1024 | 8395848 | 137439215616 | 34406137616 | 0.25034 | 0.00012 | 11259.0205 | 2818.5508 | 21.4775 | 5.62 | 0.03 | 3.99 | 可探索 |
| D-304 | 128 | 32 | 1/4 | 128 | 16380 | 1024 | 8392776 | 137439215616 | 34443878720 | 0.25061 | 0.00049 | 11259.0205 | 2821.6425 | 21.4696 | 5.62 | 0.03 | 3.99 | 可探索 |
| D-305 | 128 | 32 | 1/2 | 32 | 16383 | 1024 | 12586008 | 137439215616 | 51569032976 | 0.37521 | 0.00012 | 11259.0205 | 4224.5352 | 21.4775 | 5.62 | 0.03 | 2.67 | 需更低开销 |
| D-306 | 128 | 32 | 1/2 | 128 | 16380 | 1024 | 12582936 | 137439215616 | 51606774080 | 0.37549 | 0.00049 | 11259.0205 | 4227.6269 | 21.4696 | 5.62 | 0.03 | 2.66 | 需更低开销 |
| D-307 | 256 | 8 | 1/8 | 32 | 65532 | 256 | 8421696 | 137439215616 | 17264279568 | 0.12561 | 0.00012 | 11259.0205 | 1414.2898 | 42.9654 | 2.81 | 0.01 | 7.96 | 可探索 |
| D-308 | 256 | 8 | 1/8 | 128 | 65520 | 256 | 8418624 | 137439215616 | 17308312128 | 0.12593 | 0.00049 | 11259.0205 | 1417.8969 | 42.9497 | 2.81 | 0.01 | 7.94 | 可探索 |
| D-309 | 256 | 8 | 1/4 | 32 | 65532 | 512 | 16808512 | 137439215616 | 34440478736 | 0.25059 | 0.00012 | 11259.0205 | 2821.3640 | 42.9654 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-310 | 256 | 8 | 1/4 | 128 | 65520 | 512 | 16802368 | 137439215616 | 34478219840 | 0.25086 | 0.00049 | 11259.0205 | 2824.4558 | 42.9497 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-311 | 256 | 8 | 1/2 | 32 | 65532 | 1024 | 33583296 | 137439215616 | 68795236368 | 0.50055 | 0.00012 | 11259.0205 | 5635.7058 | 42.9654 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-312 | 256 | 8 | 1/2 | 128 | 65520 | 1024 | 33571008 | 137439215616 | 68820394560 | 0.50073 | 0.00049 | 11259.0205 | 5637.7667 | 42.9497 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-313 | 256 | 16 | 1/8 | 32 | 32766 | 256 | 4210848 | 137439215616 | 17264279568 | 0.12561 | 0.00012 | 11259.0205 | 1414.2898 | 21.4827 | 2.81 | 0.01 | 7.96 | 可探索 |
| D-314 | 256 | 16 | 1/8 | 128 | 32760 | 256 | 4209312 | 137439215616 | 17308312128 | 0.12593 | 0.00049 | 11259.0205 | 1417.8969 | 21.4748 | 2.81 | 0.01 | 7.94 | 可探索 |
| D-315 | 256 | 16 | 1/4 | 32 | 32766 | 512 | 8404256 | 137439215616 | 34440478736 | 0.25059 | 0.00012 | 11259.0205 | 2821.3640 | 21.4827 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-316 | 256 | 16 | 1/4 | 128 | 32760 | 512 | 8401184 | 137439215616 | 34478219840 | 0.25086 | 0.00049 | 11259.0205 | 2824.4558 | 21.4748 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-317 | 256 | 16 | 1/2 | 32 | 32766 | 1024 | 16791648 | 137439215616 | 68795236368 | 0.50055 | 0.00012 | 11259.0205 | 5635.7058 | 21.4827 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-318 | 256 | 16 | 1/2 | 128 | 32760 | 1024 | 16785504 | 137439215616 | 68820394560 | 0.50073 | 0.00049 | 11259.0205 | 5637.7667 | 21.4748 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-319 | 256 | 32 | 1/8 | 32 | 16383 | 256 | 2105424 | 137439215616 | 17264279568 | 0.12561 | 0.00012 | 11259.0205 | 1414.2898 | 10.7414 | 2.81 | 0.01 | 7.96 | 可探索 |
| D-320 | 256 | 32 | 1/8 | 128 | 16380 | 256 | 2104656 | 137439215616 | 17308312128 | 0.12593 | 0.00049 | 11259.0205 | 1417.8969 | 10.7374 | 2.81 | 0.01 | 7.94 | 可探索 |
| D-321 | 256 | 32 | 1/4 | 32 | 16383 | 512 | 4202128 | 137439215616 | 34440478736 | 0.25059 | 0.00012 | 11259.0205 | 2821.3640 | 10.7414 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-322 | 256 | 32 | 1/4 | 128 | 16380 | 512 | 4200592 | 137439215616 | 34478219840 | 0.25086 | 0.00049 | 11259.0205 | 2824.4558 | 10.7374 | 2.81 | 0.02 | 3.99 | 可探索 |
| D-323 | 256 | 32 | 1/2 | 32 | 16383 | 1024 | 8395824 | 137439215616 | 68795236368 | 0.50055 | 0.00012 | 11259.0205 | 5635.7058 | 10.7414 | 2.81 | 0.03 | 2.00 | 需更低开销 |
| D-324 | 256 | 32 | 1/2 | 128 | 16380 | 1024 | 8392752 | 137439215616 | 68820394560 | 0.50073 | 0.00049 | 11259.0205 | 5637.7667 | 10.7374 | 2.81 | 0.03 | 2.00 | 需更低开销 |

### D.7 独立 break-even 阈值
| 场景 | 稀疏/稠密每pair成本 | 额外耗时/稠密耗时 | 最大可保留f | 最低需省pair | 判定 |
| --- | --- | --- | --- | --- | --- |
| D-B01 | 1 | 0.02 | 0.9800 | 2.00% | 须以实测单pair成本和真实mask替换 |
| D-B02 | 1 | 0.05 | 0.9500 | 5.00% | 须以实测单pair成本和真实mask替换 |
| D-B03 | 1 | 0.10 | 0.9000 | 10.00% | 须以实测单pair成本和真实mask替换 |
| D-B04 | 1 | 0.15 | 0.8500 | 15.00% | 须以实测单pair成本和真实mask替换 |
| D-B05 | 1 | 0.20 | 0.8000 | 20.00% | 须以实测单pair成本和真实mask替换 |
| D-B06 | 1 | 0.30 | 0.7000 | 30.00% | 须以实测单pair成本和真实mask替换 |
| D-B07 | 1.25 | 0.02 | 0.7840 | 21.60% | 须以实测单pair成本和真实mask替换 |
| D-B08 | 1.25 | 0.05 | 0.7600 | 24.00% | 须以实测单pair成本和真实mask替换 |
| D-B09 | 1.25 | 0.10 | 0.7200 | 28.00% | 须以实测单pair成本和真实mask替换 |
| D-B10 | 1.25 | 0.15 | 0.6800 | 32.00% | 须以实测单pair成本和真实mask替换 |
| D-B11 | 1.25 | 0.20 | 0.6400 | 36.00% | 须以实测单pair成本和真实mask替换 |
| D-B12 | 1.25 | 0.30 | 0.5600 | 44.00% | 须以实测单pair成本和真实mask替换 |
| D-B13 | 1.5 | 0.02 | 0.6533 | 34.67% | 须以实测单pair成本和真实mask替换 |
| D-B14 | 1.5 | 0.05 | 0.6333 | 36.67% | 须以实测单pair成本和真实mask替换 |
| D-B15 | 1.5 | 0.10 | 0.6000 | 40.00% | 须以实测单pair成本和真实mask替换 |
| D-B16 | 1.5 | 0.15 | 0.5667 | 43.33% | 须以实测单pair成本和真实mask替换 |
| D-B17 | 1.5 | 0.20 | 0.5333 | 46.67% | 须以实测单pair成本和真实mask替换 |
| D-B18 | 1.5 | 0.30 | 0.4667 | 53.33% | 须以实测单pair成本和真实mask替换 |
| D-B19 | 2 | 0.02 | 0.4900 | 51.00% | 须以实测单pair成本和真实mask替换 |
| D-B20 | 2 | 0.05 | 0.4750 | 52.50% | 须以实测单pair成本和真实mask替换 |
| D-B21 | 2 | 0.10 | 0.4500 | 55.00% | 须以实测单pair成本和真实mask替换 |
| D-B22 | 2 | 0.15 | 0.4250 | 57.50% | 须以实测单pair成本和真实mask替换 |
| D-B23 | 2 | 0.20 | 0.4000 | 60.00% | 须以实测单pair成本和真实mask替换 |
| D-B24 | 2 | 0.30 | 0.3500 | 65.00% | 须以实测单pair成本和真实mask替换 |
| D-B25 | 2.5 | 0.02 | 0.3920 | 60.80% | 须以实测单pair成本和真实mask替换 |
| D-B26 | 2.5 | 0.05 | 0.3800 | 62.00% | 须以实测单pair成本和真实mask替换 |
| D-B27 | 2.5 | 0.10 | 0.3600 | 64.00% | 须以实测单pair成本和真实mask替换 |
| D-B28 | 2.5 | 0.15 | 0.3400 | 66.00% | 须以实测单pair成本和真实mask替换 |
| D-B29 | 2.5 | 0.20 | 0.3200 | 68.00% | 须以实测单pair成本和真实mask替换 |
| D-B30 | 2.5 | 0.30 | 0.2800 | 72.00% | 须以实测单pair成本和真实mask替换 |
| D-B31 | 3 | 0.02 | 0.3267 | 67.33% | 须以实测单pair成本和真实mask替换 |
| D-B32 | 3 | 0.05 | 0.3167 | 68.33% | 须以实测单pair成本和真实mask替换 |
| D-B33 | 3 | 0.10 | 0.3000 | 70.00% | 须以实测单pair成本和真实mask替换 |
| D-B34 | 3 | 0.15 | 0.2833 | 71.67% | 须以实测单pair成本和真实mask替换 |
| D-B35 | 3 | 0.20 | 0.2667 | 73.33% | 须以实测单pair成本和真实mask替换 |
| D-B36 | 3 | 0.30 | 0.2333 | 76.67% | 须以实测单pair成本和真实mask替换 |
| D-B37 | 4 | 0.02 | 0.2450 | 75.50% | 须以实测单pair成本和真实mask替换 |
| D-B38 | 4 | 0.05 | 0.2375 | 76.25% | 须以实测单pair成本和真实mask替换 |
| D-B39 | 4 | 0.10 | 0.2250 | 77.50% | 须以实测单pair成本和真实mask替换 |
| D-B40 | 4 | 0.15 | 0.2125 | 78.75% | 须以实测单pair成本和真实mask替换 |
| D-B41 | 4 | 0.20 | 0.2000 | 80.00% | 须以实测单pair成本和真实mask替换 |
| D-B42 | 4 | 0.30 | 0.1750 | 82.50% | 须以实测单pair成本和真实mask替换 |
| D-B43 | 6 | 0.02 | 0.1633 | 83.67% | 须以实测单pair成本和真实mask替换 |
| D-B44 | 6 | 0.05 | 0.1583 | 84.17% | 须以实测单pair成本和真实mask替换 |
| D-B45 | 6 | 0.10 | 0.1500 | 85.00% | 须以实测单pair成本和真实mask替换 |
| D-B46 | 6 | 0.15 | 0.1417 | 85.83% | 须以实测单pair成本和真实mask替换 |
| D-B47 | 6 | 0.20 | 0.1333 | 86.67% | 须以实测单pair成本和真实mask替换 |
| D-B48 | 6 | 0.30 | 0.1167 | 88.33% | 须以实测单pair成本和真实mask替换 |

当 BFLA 的动态 support 太大导致不满足测得 break-even，按已验证 profile 走 dense；禁止省略 mandatory/tail 只为追求本表的 f。不同的 index 精度与 query-tile sharing 即便 pair 数相同，也需独立测量 retained mass、quality 与 selector 耗时。
## 附录 E：LeapQuant 递归状态与窗口预算 [C]
每 seq 共960个 GDN value head，每 head 128×128。候选 residual INT8=16384 B/head；128 residual scale +128 smoothing scale（两者均 FP16 或均 FP32，预算中与向量 dtype 同取）；compensator c×256×dtype bytes；journal 最大稳定长度 W−1，每条 K/U 各128 个值、另加 FP32 α 4 B。卷积仍为 FP32，按 k_heads=16 预算；忽略 header/alignment、暂时第 W 条和 commit scratch。`镜像版` 额外保存原完整 FP32 矩阵但复用 conv。`native快照` 表中以每 seq s 个完整 FP32 state 假设，`repr快照` 以最大稳定 representation 独立复制 s 份，现实可共享 immutable boundary，需按实现重算。只计给定状态与快照 payload，不将 host snapshot 假定为 GPU。
| 场景 | W | c | scale/向量 | seq | 快照/seq | residual MiB | meta MiB | comp MiB | journal MiB | conv MiB | repr MiB | 带mirror MiB | FP32快照 MiB | repr快照 MiB | 相对native净省 MiB | 裸state比 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E-0001 | 4 | 0 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.00 | 1.42 | 2.81 | 19.70 | 79.70 | 0.00 | 0.00 | 43.11 | 3.189 |
| E-0002 | 4 | 0 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.00 | 1.42 | 2.81 | 19.70 | 79.70 | 62.81 | 19.70 | 43.11 | 3.189 |
| E-0003 | 4 | 0 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.00 | 1.42 | 2.81 | 19.70 | 79.70 | 125.62 | 39.40 | 43.11 | 3.189 |
| E-0004 | 4 | 0 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.00 | 2.83 | 5.62 | 39.40 | 159.40 | 0.00 | 0.00 | 86.23 | 3.189 |
| E-0005 | 4 | 0 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.00 | 2.83 | 5.62 | 39.40 | 159.40 | 125.62 | 39.40 | 86.23 | 3.189 |
| E-0006 | 4 | 0 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.00 | 2.83 | 5.62 | 39.40 | 159.40 | 251.25 | 78.79 | 86.23 | 3.189 |
| E-0007 | 4 | 0 | FP16 | 3 | 0 | 45.00 | 1.41 | 0.00 | 4.25 | 8.44 | 59.10 | 239.10 | 0.00 | 0.00 | 129.34 | 3.189 |
| E-0008 | 4 | 0 | FP16 | 3 | 1 | 45.00 | 1.41 | 0.00 | 4.25 | 8.44 | 59.10 | 239.10 | 188.44 | 59.10 | 129.34 | 3.189 |
| E-0009 | 4 | 0 | FP16 | 3 | 2 | 45.00 | 1.41 | 0.00 | 4.25 | 8.44 | 59.10 | 239.10 | 376.88 | 118.19 | 129.34 | 3.189 |
| E-0010 | 4 | 0 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.00 | 2.82 | 2.81 | 21.57 | 81.57 | 0.00 | 0.00 | 41.24 | 2.912 |
| E-0011 | 4 | 0 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.00 | 2.82 | 2.81 | 21.57 | 81.57 | 62.81 | 21.57 | 41.24 | 2.912 |
| E-0012 | 4 | 0 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.00 | 2.82 | 2.81 | 21.57 | 81.57 | 125.62 | 43.15 | 41.24 | 2.912 |
| E-0013 | 4 | 0 | FP32 | 2 | 0 | 30.00 | 1.88 | 0.00 | 5.65 | 5.62 | 43.15 | 163.15 | 0.00 | 0.00 | 82.48 | 2.912 |
| E-0014 | 4 | 0 | FP32 | 2 | 1 | 30.00 | 1.88 | 0.00 | 5.65 | 5.62 | 43.15 | 163.15 | 125.62 | 43.15 | 82.48 | 2.912 |
| E-0015 | 4 | 0 | FP32 | 2 | 2 | 30.00 | 1.88 | 0.00 | 5.65 | 5.62 | 43.15 | 163.15 | 251.25 | 86.29 | 82.48 | 2.912 |
| E-0016 | 4 | 0 | FP32 | 3 | 0 | 45.00 | 2.81 | 0.00 | 8.47 | 8.44 | 64.72 | 244.72 | 0.00 | 0.00 | 123.72 | 2.912 |
| E-0017 | 4 | 0 | FP32 | 3 | 1 | 45.00 | 2.81 | 0.00 | 8.47 | 8.44 | 64.72 | 244.72 | 188.44 | 64.72 | 123.72 | 2.912 |
| E-0018 | 4 | 0 | FP32 | 3 | 2 | 45.00 | 2.81 | 0.00 | 8.47 | 8.44 | 64.72 | 244.72 | 376.88 | 129.44 | 123.72 | 2.912 |
| E-0019 | 4 | 1 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.47 | 1.42 | 2.81 | 20.17 | 80.17 | 0.00 | 0.00 | 42.65 | 3.115 |
| E-0020 | 4 | 1 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.47 | 1.42 | 2.81 | 20.17 | 80.17 | 62.81 | 20.17 | 42.65 | 3.115 |
| E-0021 | 4 | 1 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.47 | 1.42 | 2.81 | 20.17 | 80.17 | 125.62 | 40.33 | 42.65 | 3.115 |
| E-0022 | 4 | 1 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.94 | 2.83 | 5.62 | 40.33 | 160.33 | 0.00 | 0.00 | 85.29 | 3.115 |
| E-0023 | 4 | 1 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.94 | 2.83 | 5.62 | 40.33 | 160.33 | 125.62 | 40.33 | 85.29 | 3.115 |
| E-0024 | 4 | 1 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.94 | 2.83 | 5.62 | 40.33 | 160.33 | 251.25 | 80.67 | 85.29 | 3.115 |
| E-0025 | 4 | 1 | FP16 | 3 | 0 | 45.00 | 1.41 | 1.41 | 4.25 | 8.44 | 60.50 | 240.50 | 0.00 | 0.00 | 127.94 | 3.115 |
| E-0026 | 4 | 1 | FP16 | 3 | 1 | 45.00 | 1.41 | 1.41 | 4.25 | 8.44 | 60.50 | 240.50 | 188.44 | 60.50 | 127.94 | 3.115 |
| E-0027 | 4 | 1 | FP16 | 3 | 2 | 45.00 | 1.41 | 1.41 | 4.25 | 8.44 | 60.50 | 240.50 | 376.88 | 121.00 | 127.94 | 3.115 |
| E-0028 | 4 | 1 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.94 | 2.82 | 2.81 | 22.51 | 82.51 | 0.00 | 0.00 | 40.30 | 2.790 |
| E-0029 | 4 | 1 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.94 | 2.82 | 2.81 | 22.51 | 82.51 | 62.81 | 22.51 | 40.30 | 2.790 |
| E-0030 | 4 | 1 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.94 | 2.82 | 2.81 | 22.51 | 82.51 | 125.62 | 45.02 | 40.30 | 2.790 |
| E-0031 | 4 | 1 | FP32 | 2 | 0 | 30.00 | 1.88 | 1.88 | 5.65 | 5.62 | 45.02 | 165.02 | 0.00 | 0.00 | 80.60 | 2.790 |
| E-0032 | 4 | 1 | FP32 | 2 | 1 | 30.00 | 1.88 | 1.88 | 5.65 | 5.62 | 45.02 | 165.02 | 125.62 | 45.02 | 80.60 | 2.790 |
| E-0033 | 4 | 1 | FP32 | 2 | 2 | 30.00 | 1.88 | 1.88 | 5.65 | 5.62 | 45.02 | 165.02 | 251.25 | 90.04 | 80.60 | 2.790 |
| E-0034 | 4 | 1 | FP32 | 3 | 0 | 45.00 | 2.81 | 2.81 | 8.47 | 8.44 | 67.53 | 247.53 | 0.00 | 0.00 | 120.90 | 2.790 |
| E-0035 | 4 | 1 | FP32 | 3 | 1 | 45.00 | 2.81 | 2.81 | 8.47 | 8.44 | 67.53 | 247.53 | 188.44 | 67.53 | 120.90 | 2.790 |
| E-0036 | 4 | 1 | FP32 | 3 | 2 | 45.00 | 2.81 | 2.81 | 8.47 | 8.44 | 67.53 | 247.53 | 376.88 | 135.07 | 120.90 | 2.790 |
| E-0037 | 4 | 2 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.94 | 1.42 | 2.81 | 20.64 | 80.64 | 0.00 | 0.00 | 42.18 | 3.044 |
| E-0038 | 4 | 2 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.94 | 1.42 | 2.81 | 20.64 | 80.64 | 62.81 | 20.64 | 42.18 | 3.044 |
| E-0039 | 4 | 2 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.94 | 1.42 | 2.81 | 20.64 | 80.64 | 125.62 | 41.27 | 42.18 | 3.044 |
| E-0040 | 4 | 2 | FP16 | 2 | 0 | 30.00 | 0.94 | 1.88 | 2.83 | 5.62 | 41.27 | 161.27 | 0.00 | 0.00 | 84.35 | 3.044 |
| E-0041 | 4 | 2 | FP16 | 2 | 1 | 30.00 | 0.94 | 1.88 | 2.83 | 5.62 | 41.27 | 161.27 | 125.62 | 41.27 | 84.35 | 3.044 |
| E-0042 | 4 | 2 | FP16 | 2 | 2 | 30.00 | 0.94 | 1.88 | 2.83 | 5.62 | 41.27 | 161.27 | 251.25 | 82.54 | 84.35 | 3.044 |
| E-0043 | 4 | 2 | FP16 | 3 | 0 | 45.00 | 1.41 | 2.81 | 4.25 | 8.44 | 61.91 | 241.91 | 0.00 | 0.00 | 126.53 | 3.044 |
| E-0044 | 4 | 2 | FP16 | 3 | 1 | 45.00 | 1.41 | 2.81 | 4.25 | 8.44 | 61.91 | 241.91 | 188.44 | 61.91 | 126.53 | 3.044 |
| E-0045 | 4 | 2 | FP16 | 3 | 2 | 45.00 | 1.41 | 2.81 | 4.25 | 8.44 | 61.91 | 241.91 | 376.88 | 123.82 | 126.53 | 3.044 |
| E-0046 | 4 | 2 | FP32 | 1 | 0 | 15.00 | 0.94 | 1.88 | 2.82 | 2.81 | 23.45 | 83.45 | 0.00 | 0.00 | 39.36 | 2.679 |
| E-0047 | 4 | 2 | FP32 | 1 | 1 | 15.00 | 0.94 | 1.88 | 2.82 | 2.81 | 23.45 | 83.45 | 62.81 | 23.45 | 39.36 | 2.679 |
| E-0048 | 4 | 2 | FP32 | 1 | 2 | 15.00 | 0.94 | 1.88 | 2.82 | 2.81 | 23.45 | 83.45 | 125.62 | 46.90 | 39.36 | 2.679 |
| E-0049 | 4 | 2 | FP32 | 2 | 0 | 30.00 | 1.88 | 3.75 | 5.65 | 5.62 | 46.90 | 166.90 | 0.00 | 0.00 | 78.73 | 2.679 |
| E-0050 | 4 | 2 | FP32 | 2 | 1 | 30.00 | 1.88 | 3.75 | 5.65 | 5.62 | 46.90 | 166.90 | 125.62 | 46.90 | 78.73 | 2.679 |
| E-0051 | 4 | 2 | FP32 | 2 | 2 | 30.00 | 1.88 | 3.75 | 5.65 | 5.62 | 46.90 | 166.90 | 251.25 | 93.79 | 78.73 | 2.679 |
| E-0052 | 4 | 2 | FP32 | 3 | 0 | 45.00 | 2.81 | 5.62 | 8.47 | 8.44 | 70.35 | 250.35 | 0.00 | 0.00 | 118.09 | 2.679 |
| E-0053 | 4 | 2 | FP32 | 3 | 1 | 45.00 | 2.81 | 5.62 | 8.47 | 8.44 | 70.35 | 250.35 | 188.44 | 70.35 | 118.09 | 2.679 |
| E-0054 | 4 | 2 | FP32 | 3 | 2 | 45.00 | 2.81 | 5.62 | 8.47 | 8.44 | 70.35 | 250.35 | 376.88 | 140.69 | 118.09 | 2.679 |
| E-0055 | 4 | 4 | FP16 | 1 | 0 | 15.00 | 0.47 | 1.88 | 1.42 | 2.81 | 21.57 | 81.57 | 0.00 | 0.00 | 41.24 | 2.912 |
| E-0056 | 4 | 4 | FP16 | 1 | 1 | 15.00 | 0.47 | 1.88 | 1.42 | 2.81 | 21.57 | 81.57 | 62.81 | 21.57 | 41.24 | 2.912 |
| E-0057 | 4 | 4 | FP16 | 1 | 2 | 15.00 | 0.47 | 1.88 | 1.42 | 2.81 | 21.57 | 81.57 | 125.62 | 43.15 | 41.24 | 2.912 |
| E-0058 | 4 | 4 | FP16 | 2 | 0 | 30.00 | 0.94 | 3.75 | 2.83 | 5.62 | 43.15 | 163.15 | 0.00 | 0.00 | 82.48 | 2.912 |
| E-0059 | 4 | 4 | FP16 | 2 | 1 | 30.00 | 0.94 | 3.75 | 2.83 | 5.62 | 43.15 | 163.15 | 125.62 | 43.15 | 82.48 | 2.912 |
| E-0060 | 4 | 4 | FP16 | 2 | 2 | 30.00 | 0.94 | 3.75 | 2.83 | 5.62 | 43.15 | 163.15 | 251.25 | 86.29 | 82.48 | 2.912 |
| E-0061 | 4 | 4 | FP16 | 3 | 0 | 45.00 | 1.41 | 5.62 | 4.25 | 8.44 | 64.72 | 244.72 | 0.00 | 0.00 | 123.72 | 2.912 |
| E-0062 | 4 | 4 | FP16 | 3 | 1 | 45.00 | 1.41 | 5.62 | 4.25 | 8.44 | 64.72 | 244.72 | 188.44 | 64.72 | 123.72 | 2.912 |
| E-0063 | 4 | 4 | FP16 | 3 | 2 | 45.00 | 1.41 | 5.62 | 4.25 | 8.44 | 64.72 | 244.72 | 376.88 | 129.44 | 123.72 | 2.912 |
| E-0064 | 4 | 4 | FP32 | 1 | 0 | 15.00 | 0.94 | 3.75 | 2.82 | 2.81 | 25.32 | 85.32 | 0.00 | 0.00 | 37.49 | 2.480 |
| E-0065 | 4 | 4 | FP32 | 1 | 1 | 15.00 | 0.94 | 3.75 | 2.82 | 2.81 | 25.32 | 85.32 | 62.81 | 25.32 | 37.49 | 2.480 |
| E-0066 | 4 | 4 | FP32 | 1 | 2 | 15.00 | 0.94 | 3.75 | 2.82 | 2.81 | 25.32 | 85.32 | 125.62 | 50.65 | 37.49 | 2.480 |
| E-0067 | 4 | 4 | FP32 | 2 | 0 | 30.00 | 1.88 | 7.50 | 5.65 | 5.62 | 50.65 | 170.65 | 0.00 | 0.00 | 74.98 | 2.480 |
| E-0068 | 4 | 4 | FP32 | 2 | 1 | 30.00 | 1.88 | 7.50 | 5.65 | 5.62 | 50.65 | 170.65 | 125.62 | 50.65 | 74.98 | 2.480 |
| E-0069 | 4 | 4 | FP32 | 2 | 2 | 30.00 | 1.88 | 7.50 | 5.65 | 5.62 | 50.65 | 170.65 | 251.25 | 101.29 | 74.98 | 2.480 |
| E-0070 | 4 | 4 | FP32 | 3 | 0 | 45.00 | 2.81 | 11.25 | 8.47 | 8.44 | 75.97 | 255.97 | 0.00 | 0.00 | 112.47 | 2.480 |
| E-0071 | 4 | 4 | FP32 | 3 | 1 | 45.00 | 2.81 | 11.25 | 8.47 | 8.44 | 75.97 | 255.97 | 188.44 | 75.97 | 112.47 | 2.480 |
| E-0072 | 4 | 4 | FP32 | 3 | 2 | 45.00 | 2.81 | 11.25 | 8.47 | 8.44 | 75.97 | 255.97 | 376.88 | 151.94 | 112.47 | 2.480 |
| E-0073 | 8 | 0 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.00 | 3.31 | 2.81 | 21.59 | 81.59 | 0.00 | 0.00 | 41.22 | 2.910 |
| E-0074 | 8 | 0 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.00 | 3.31 | 2.81 | 21.59 | 81.59 | 62.81 | 21.59 | 41.22 | 2.910 |
| E-0075 | 8 | 0 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.00 | 3.31 | 2.81 | 21.59 | 81.59 | 125.62 | 43.18 | 41.22 | 2.910 |
| E-0076 | 8 | 0 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.00 | 6.61 | 5.62 | 43.18 | 163.18 | 0.00 | 0.00 | 82.45 | 2.910 |
| E-0077 | 8 | 0 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.00 | 6.61 | 5.62 | 43.18 | 163.18 | 125.62 | 43.18 | 82.45 | 2.910 |
| E-0078 | 8 | 0 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.00 | 6.61 | 5.62 | 43.18 | 163.18 | 251.25 | 86.35 | 82.45 | 2.910 |
| E-0079 | 8 | 0 | FP16 | 3 | 0 | 45.00 | 1.41 | 0.00 | 9.92 | 8.44 | 64.76 | 244.76 | 0.00 | 0.00 | 123.67 | 2.910 |
| E-0080 | 8 | 0 | FP16 | 3 | 1 | 45.00 | 1.41 | 0.00 | 9.92 | 8.44 | 64.76 | 244.76 | 188.44 | 64.76 | 123.67 | 2.910 |
| E-0081 | 8 | 0 | FP16 | 3 | 2 | 45.00 | 1.41 | 0.00 | 9.92 | 8.44 | 64.76 | 244.76 | 376.88 | 129.53 | 123.67 | 2.910 |
| E-0082 | 8 | 0 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.00 | 6.59 | 2.81 | 25.34 | 85.34 | 0.00 | 0.00 | 37.47 | 2.479 |
| E-0083 | 8 | 0 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.00 | 6.59 | 2.81 | 25.34 | 85.34 | 62.81 | 25.34 | 37.47 | 2.479 |
| E-0084 | 8 | 0 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.00 | 6.59 | 2.81 | 25.34 | 85.34 | 125.62 | 50.68 | 37.47 | 2.479 |
| E-0085 | 8 | 0 | FP32 | 2 | 0 | 30.00 | 1.88 | 0.00 | 13.18 | 5.62 | 50.68 | 170.68 | 0.00 | 0.00 | 74.95 | 2.479 |
| E-0086 | 8 | 0 | FP32 | 2 | 1 | 30.00 | 1.88 | 0.00 | 13.18 | 5.62 | 50.68 | 170.68 | 125.62 | 50.68 | 74.95 | 2.479 |
| E-0087 | 8 | 0 | FP32 | 2 | 2 | 30.00 | 1.88 | 0.00 | 13.18 | 5.62 | 50.68 | 170.68 | 251.25 | 101.35 | 74.95 | 2.479 |
| E-0088 | 8 | 0 | FP32 | 3 | 0 | 45.00 | 2.81 | 0.00 | 19.76 | 8.44 | 76.01 | 256.01 | 0.00 | 0.00 | 112.42 | 2.479 |
| E-0089 | 8 | 0 | FP32 | 3 | 1 | 45.00 | 2.81 | 0.00 | 19.76 | 8.44 | 76.01 | 256.01 | 188.44 | 76.01 | 112.42 | 2.479 |
| E-0090 | 8 | 0 | FP32 | 3 | 2 | 45.00 | 2.81 | 0.00 | 19.76 | 8.44 | 76.01 | 256.01 | 376.88 | 152.03 | 112.42 | 2.479 |
| E-0091 | 8 | 1 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.47 | 3.31 | 2.81 | 22.06 | 82.06 | 0.00 | 0.00 | 40.76 | 2.848 |
| E-0092 | 8 | 1 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.47 | 3.31 | 2.81 | 22.06 | 82.06 | 62.81 | 22.06 | 40.76 | 2.848 |
| E-0093 | 8 | 1 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.47 | 3.31 | 2.81 | 22.06 | 82.06 | 125.62 | 44.11 | 40.76 | 2.848 |
| E-0094 | 8 | 1 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.94 | 6.61 | 5.62 | 44.11 | 164.11 | 0.00 | 0.00 | 81.51 | 2.848 |
| E-0095 | 8 | 1 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.94 | 6.61 | 5.62 | 44.11 | 164.11 | 125.62 | 44.11 | 81.51 | 2.848 |
| E-0096 | 8 | 1 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.94 | 6.61 | 5.62 | 44.11 | 164.11 | 251.25 | 88.23 | 81.51 | 2.848 |
| E-0097 | 8 | 1 | FP16 | 3 | 0 | 45.00 | 1.41 | 1.41 | 9.92 | 8.44 | 66.17 | 246.17 | 0.00 | 0.00 | 122.27 | 2.848 |
| E-0098 | 8 | 1 | FP16 | 3 | 1 | 45.00 | 1.41 | 1.41 | 9.92 | 8.44 | 66.17 | 246.17 | 188.44 | 66.17 | 122.27 | 2.848 |
| E-0099 | 8 | 1 | FP16 | 3 | 2 | 45.00 | 1.41 | 1.41 | 9.92 | 8.44 | 66.17 | 246.17 | 376.88 | 132.34 | 122.27 | 2.848 |
| E-0100 | 8 | 1 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.94 | 6.59 | 2.81 | 26.28 | 86.28 | 0.00 | 0.00 | 36.54 | 2.391 |
| E-0101 | 8 | 1 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.94 | 6.59 | 2.81 | 26.28 | 86.28 | 62.81 | 26.28 | 36.54 | 2.391 |
| E-0102 | 8 | 1 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.94 | 6.59 | 2.81 | 26.28 | 86.28 | 125.62 | 52.55 | 36.54 | 2.391 |
| E-0103 | 8 | 1 | FP32 | 2 | 0 | 30.00 | 1.88 | 1.88 | 13.18 | 5.62 | 52.55 | 172.55 | 0.00 | 0.00 | 73.07 | 2.391 |
| E-0104 | 8 | 1 | FP32 | 2 | 1 | 30.00 | 1.88 | 1.88 | 13.18 | 5.62 | 52.55 | 172.55 | 125.62 | 52.55 | 73.07 | 2.391 |
| E-0105 | 8 | 1 | FP32 | 2 | 2 | 30.00 | 1.88 | 1.88 | 13.18 | 5.62 | 52.55 | 172.55 | 251.25 | 105.10 | 73.07 | 2.391 |
| E-0106 | 8 | 1 | FP32 | 3 | 0 | 45.00 | 2.81 | 2.81 | 19.76 | 8.44 | 78.83 | 258.83 | 0.00 | 0.00 | 109.61 | 2.391 |
| E-0107 | 8 | 1 | FP32 | 3 | 1 | 45.00 | 2.81 | 2.81 | 19.76 | 8.44 | 78.83 | 258.83 | 188.44 | 78.83 | 109.61 | 2.391 |
| E-0108 | 8 | 1 | FP32 | 3 | 2 | 45.00 | 2.81 | 2.81 | 19.76 | 8.44 | 78.83 | 258.83 | 376.88 | 157.65 | 109.61 | 2.391 |
| E-0109 | 8 | 2 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.94 | 3.31 | 2.81 | 22.53 | 82.53 | 0.00 | 0.00 | 40.29 | 2.788 |
| E-0110 | 8 | 2 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.94 | 3.31 | 2.81 | 22.53 | 82.53 | 62.81 | 22.53 | 40.29 | 2.788 |
| E-0111 | 8 | 2 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.94 | 3.31 | 2.81 | 22.53 | 82.53 | 125.62 | 45.05 | 40.29 | 2.788 |
| E-0112 | 8 | 2 | FP16 | 2 | 0 | 30.00 | 0.94 | 1.88 | 6.61 | 5.62 | 45.05 | 165.05 | 0.00 | 0.00 | 80.57 | 2.788 |
| E-0113 | 8 | 2 | FP16 | 2 | 1 | 30.00 | 0.94 | 1.88 | 6.61 | 5.62 | 45.05 | 165.05 | 125.62 | 45.05 | 80.57 | 2.788 |
| E-0114 | 8 | 2 | FP16 | 2 | 2 | 30.00 | 0.94 | 1.88 | 6.61 | 5.62 | 45.05 | 165.05 | 251.25 | 90.10 | 80.57 | 2.788 |
| E-0115 | 8 | 2 | FP16 | 3 | 0 | 45.00 | 1.41 | 2.81 | 9.92 | 8.44 | 67.58 | 247.58 | 0.00 | 0.00 | 120.86 | 2.788 |
| E-0116 | 8 | 2 | FP16 | 3 | 1 | 45.00 | 1.41 | 2.81 | 9.92 | 8.44 | 67.58 | 247.58 | 188.44 | 67.58 | 120.86 | 2.788 |
| E-0117 | 8 | 2 | FP16 | 3 | 2 | 45.00 | 1.41 | 2.81 | 9.92 | 8.44 | 67.58 | 247.58 | 376.88 | 135.15 | 120.86 | 2.788 |
| E-0118 | 8 | 2 | FP32 | 1 | 0 | 15.00 | 0.94 | 1.88 | 6.59 | 2.81 | 27.21 | 87.21 | 0.00 | 0.00 | 35.60 | 2.308 |
| E-0119 | 8 | 2 | FP32 | 1 | 1 | 15.00 | 0.94 | 1.88 | 6.59 | 2.81 | 27.21 | 87.21 | 62.81 | 27.21 | 35.60 | 2.308 |
| E-0120 | 8 | 2 | FP32 | 1 | 2 | 15.00 | 0.94 | 1.88 | 6.59 | 2.81 | 27.21 | 87.21 | 125.62 | 54.43 | 35.60 | 2.308 |
| E-0121 | 8 | 2 | FP32 | 2 | 0 | 30.00 | 1.88 | 3.75 | 13.18 | 5.62 | 54.43 | 174.43 | 0.00 | 0.00 | 71.20 | 2.308 |
| E-0122 | 8 | 2 | FP32 | 2 | 1 | 30.00 | 1.88 | 3.75 | 13.18 | 5.62 | 54.43 | 174.43 | 125.62 | 54.43 | 71.20 | 2.308 |
| E-0123 | 8 | 2 | FP32 | 2 | 2 | 30.00 | 1.88 | 3.75 | 13.18 | 5.62 | 54.43 | 174.43 | 251.25 | 108.85 | 71.20 | 2.308 |
| E-0124 | 8 | 2 | FP32 | 3 | 0 | 45.00 | 2.81 | 5.62 | 19.76 | 8.44 | 81.64 | 261.64 | 0.00 | 0.00 | 106.80 | 2.308 |
| E-0125 | 8 | 2 | FP32 | 3 | 1 | 45.00 | 2.81 | 5.62 | 19.76 | 8.44 | 81.64 | 261.64 | 188.44 | 81.64 | 106.80 | 2.308 |
| E-0126 | 8 | 2 | FP32 | 3 | 2 | 45.00 | 2.81 | 5.62 | 19.76 | 8.44 | 81.64 | 261.64 | 376.88 | 163.28 | 106.80 | 2.308 |
| E-0127 | 8 | 4 | FP16 | 1 | 0 | 15.00 | 0.47 | 1.88 | 3.31 | 2.81 | 23.46 | 83.46 | 0.00 | 0.00 | 39.35 | 2.677 |
| E-0128 | 8 | 4 | FP16 | 1 | 1 | 15.00 | 0.47 | 1.88 | 3.31 | 2.81 | 23.46 | 83.46 | 62.81 | 23.46 | 39.35 | 2.677 |
| E-0129 | 8 | 4 | FP16 | 1 | 2 | 15.00 | 0.47 | 1.88 | 3.31 | 2.81 | 23.46 | 83.46 | 125.62 | 46.93 | 39.35 | 2.677 |
| E-0130 | 8 | 4 | FP16 | 2 | 0 | 30.00 | 0.94 | 3.75 | 6.61 | 5.62 | 46.93 | 166.93 | 0.00 | 0.00 | 78.70 | 2.677 |
| E-0131 | 8 | 4 | FP16 | 2 | 1 | 30.00 | 0.94 | 3.75 | 6.61 | 5.62 | 46.93 | 166.93 | 125.62 | 46.93 | 78.70 | 2.677 |
| E-0132 | 8 | 4 | FP16 | 2 | 2 | 30.00 | 0.94 | 3.75 | 6.61 | 5.62 | 46.93 | 166.93 | 251.25 | 93.85 | 78.70 | 2.677 |
| E-0133 | 8 | 4 | FP16 | 3 | 0 | 45.00 | 1.41 | 5.62 | 9.92 | 8.44 | 70.39 | 250.39 | 0.00 | 0.00 | 118.05 | 2.677 |
| E-0134 | 8 | 4 | FP16 | 3 | 1 | 45.00 | 1.41 | 5.62 | 9.92 | 8.44 | 70.39 | 250.39 | 188.44 | 70.39 | 118.05 | 2.677 |
| E-0135 | 8 | 4 | FP16 | 3 | 2 | 45.00 | 1.41 | 5.62 | 9.92 | 8.44 | 70.39 | 250.39 | 376.88 | 140.78 | 118.05 | 2.677 |
| E-0136 | 8 | 4 | FP32 | 1 | 0 | 15.00 | 0.94 | 3.75 | 6.59 | 2.81 | 29.09 | 89.09 | 0.00 | 0.00 | 33.72 | 2.159 |
| E-0137 | 8 | 4 | FP32 | 1 | 1 | 15.00 | 0.94 | 3.75 | 6.59 | 2.81 | 29.09 | 89.09 | 62.81 | 29.09 | 33.72 | 2.159 |
| E-0138 | 8 | 4 | FP32 | 1 | 2 | 15.00 | 0.94 | 3.75 | 6.59 | 2.81 | 29.09 | 89.09 | 125.62 | 58.18 | 33.72 | 2.159 |
| E-0139 | 8 | 4 | FP32 | 2 | 0 | 30.00 | 1.88 | 7.50 | 13.18 | 5.62 | 58.18 | 178.18 | 0.00 | 0.00 | 67.45 | 2.159 |
| E-0140 | 8 | 4 | FP32 | 2 | 1 | 30.00 | 1.88 | 7.50 | 13.18 | 5.62 | 58.18 | 178.18 | 125.62 | 58.18 | 67.45 | 2.159 |
| E-0141 | 8 | 4 | FP32 | 2 | 2 | 30.00 | 1.88 | 7.50 | 13.18 | 5.62 | 58.18 | 178.18 | 251.25 | 116.35 | 67.45 | 2.159 |
| E-0142 | 8 | 4 | FP32 | 3 | 0 | 45.00 | 2.81 | 11.25 | 19.76 | 8.44 | 87.26 | 267.26 | 0.00 | 0.00 | 101.17 | 2.159 |
| E-0143 | 8 | 4 | FP32 | 3 | 1 | 45.00 | 2.81 | 11.25 | 19.76 | 8.44 | 87.26 | 267.26 | 188.44 | 87.26 | 101.17 | 2.159 |
| E-0144 | 8 | 4 | FP32 | 3 | 2 | 45.00 | 2.81 | 11.25 | 19.76 | 8.44 | 87.26 | 267.26 | 376.88 | 174.53 | 101.17 | 2.159 |
| E-0145 | 16 | 0 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.00 | 7.09 | 2.81 | 25.37 | 85.37 | 0.00 | 0.00 | 37.45 | 2.476 |
| E-0146 | 16 | 0 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.00 | 7.09 | 2.81 | 25.37 | 85.37 | 62.81 | 25.37 | 37.45 | 2.476 |
| E-0147 | 16 | 0 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.00 | 7.09 | 2.81 | 25.37 | 85.37 | 125.62 | 50.73 | 37.45 | 2.476 |
| E-0148 | 16 | 0 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.00 | 14.17 | 5.62 | 50.73 | 170.73 | 0.00 | 0.00 | 74.89 | 2.476 |
| E-0149 | 16 | 0 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.00 | 14.17 | 5.62 | 50.73 | 170.73 | 125.62 | 50.73 | 74.89 | 2.476 |
| E-0150 | 16 | 0 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.00 | 14.17 | 5.62 | 50.73 | 170.73 | 251.25 | 101.47 | 74.89 | 2.476 |
| E-0151 | 16 | 0 | FP16 | 3 | 0 | 45.00 | 1.41 | 0.00 | 21.26 | 8.44 | 76.10 | 256.10 | 0.00 | 0.00 | 112.34 | 2.476 |
| E-0152 | 16 | 0 | FP16 | 3 | 1 | 45.00 | 1.41 | 0.00 | 21.26 | 8.44 | 76.10 | 256.10 | 188.44 | 76.10 | 112.34 | 2.476 |
| E-0153 | 16 | 0 | FP16 | 3 | 2 | 45.00 | 1.41 | 0.00 | 21.26 | 8.44 | 76.10 | 256.10 | 376.88 | 152.20 | 112.34 | 2.476 |
| E-0154 | 16 | 0 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.00 | 14.12 | 2.81 | 32.87 | 92.87 | 0.00 | 0.00 | 29.95 | 1.911 |
| E-0155 | 16 | 0 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.00 | 14.12 | 2.81 | 32.87 | 92.87 | 62.81 | 32.87 | 29.95 | 1.911 |
| E-0156 | 16 | 0 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.00 | 14.12 | 2.81 | 32.87 | 92.87 | 125.62 | 65.73 | 29.95 | 1.911 |
| E-0157 | 16 | 0 | FP32 | 2 | 0 | 30.00 | 1.88 | 0.00 | 28.23 | 5.62 | 65.73 | 185.73 | 0.00 | 0.00 | 59.89 | 1.911 |
| E-0158 | 16 | 0 | FP32 | 2 | 1 | 30.00 | 1.88 | 0.00 | 28.23 | 5.62 | 65.73 | 185.73 | 125.62 | 65.73 | 59.89 | 1.911 |
| E-0159 | 16 | 0 | FP32 | 2 | 2 | 30.00 | 1.88 | 0.00 | 28.23 | 5.62 | 65.73 | 185.73 | 251.25 | 131.47 | 59.89 | 1.911 |
| E-0160 | 16 | 0 | FP32 | 3 | 0 | 45.00 | 2.81 | 0.00 | 42.35 | 8.44 | 98.60 | 278.60 | 0.00 | 0.00 | 89.84 | 1.911 |
| E-0161 | 16 | 0 | FP32 | 3 | 1 | 45.00 | 2.81 | 0.00 | 42.35 | 8.44 | 98.60 | 278.60 | 188.44 | 98.60 | 89.84 | 1.911 |
| E-0162 | 16 | 0 | FP32 | 3 | 2 | 45.00 | 2.81 | 0.00 | 42.35 | 8.44 | 98.60 | 278.60 | 376.88 | 197.20 | 89.84 | 1.911 |
| E-0163 | 16 | 1 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.47 | 7.09 | 2.81 | 25.84 | 85.84 | 0.00 | 0.00 | 36.98 | 2.431 |
| E-0164 | 16 | 1 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.47 | 7.09 | 2.81 | 25.84 | 85.84 | 62.81 | 25.84 | 36.98 | 2.431 |
| E-0165 | 16 | 1 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.47 | 7.09 | 2.81 | 25.84 | 85.84 | 125.62 | 51.67 | 36.98 | 2.431 |
| E-0166 | 16 | 1 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.94 | 14.17 | 5.62 | 51.67 | 171.67 | 0.00 | 0.00 | 73.95 | 2.431 |
| E-0167 | 16 | 1 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.94 | 14.17 | 5.62 | 51.67 | 171.67 | 125.62 | 51.67 | 73.95 | 2.431 |
| E-0168 | 16 | 1 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.94 | 14.17 | 5.62 | 51.67 | 171.67 | 251.25 | 103.34 | 73.95 | 2.431 |
| E-0169 | 16 | 1 | FP16 | 3 | 0 | 45.00 | 1.41 | 1.41 | 21.26 | 8.44 | 77.51 | 257.51 | 0.00 | 0.00 | 110.93 | 2.431 |
| E-0170 | 16 | 1 | FP16 | 3 | 1 | 45.00 | 1.41 | 1.41 | 21.26 | 8.44 | 77.51 | 257.51 | 188.44 | 77.51 | 110.93 | 2.431 |
| E-0171 | 16 | 1 | FP16 | 3 | 2 | 45.00 | 1.41 | 1.41 | 21.26 | 8.44 | 77.51 | 257.51 | 376.88 | 155.02 | 110.93 | 2.431 |
| E-0172 | 16 | 1 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.94 | 14.12 | 2.81 | 33.80 | 93.80 | 0.00 | 0.00 | 29.01 | 1.858 |
| E-0173 | 16 | 1 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.94 | 14.12 | 2.81 | 33.80 | 93.80 | 62.81 | 33.80 | 29.01 | 1.858 |
| E-0174 | 16 | 1 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.94 | 14.12 | 2.81 | 33.80 | 93.80 | 125.62 | 67.61 | 29.01 | 1.858 |
| E-0175 | 16 | 1 | FP32 | 2 | 0 | 30.00 | 1.88 | 1.88 | 28.23 | 5.62 | 67.61 | 187.61 | 0.00 | 0.00 | 58.02 | 1.858 |
| E-0176 | 16 | 1 | FP32 | 2 | 1 | 30.00 | 1.88 | 1.88 | 28.23 | 5.62 | 67.61 | 187.61 | 125.62 | 67.61 | 58.02 | 1.858 |
| E-0177 | 16 | 1 | FP32 | 2 | 2 | 30.00 | 1.88 | 1.88 | 28.23 | 5.62 | 67.61 | 187.61 | 251.25 | 135.22 | 58.02 | 1.858 |
| E-0178 | 16 | 1 | FP32 | 3 | 0 | 45.00 | 2.81 | 2.81 | 42.35 | 8.44 | 101.41 | 281.41 | 0.00 | 0.00 | 87.02 | 1.858 |
| E-0179 | 16 | 1 | FP32 | 3 | 1 | 45.00 | 2.81 | 2.81 | 42.35 | 8.44 | 101.41 | 281.41 | 188.44 | 101.41 | 87.02 | 1.858 |
| E-0180 | 16 | 1 | FP32 | 3 | 2 | 45.00 | 2.81 | 2.81 | 42.35 | 8.44 | 101.41 | 281.41 | 376.88 | 202.83 | 87.02 | 1.858 |
| E-0181 | 16 | 2 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.94 | 7.09 | 2.81 | 26.30 | 86.30 | 0.00 | 0.00 | 36.51 | 2.388 |
| E-0182 | 16 | 2 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.94 | 7.09 | 2.81 | 26.30 | 86.30 | 62.81 | 26.30 | 36.51 | 2.388 |
| E-0183 | 16 | 2 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.94 | 7.09 | 2.81 | 26.30 | 86.30 | 125.62 | 52.61 | 36.51 | 2.388 |
| E-0184 | 16 | 2 | FP16 | 2 | 0 | 30.00 | 0.94 | 1.88 | 14.17 | 5.62 | 52.61 | 172.61 | 0.00 | 0.00 | 73.02 | 2.388 |
| E-0185 | 16 | 2 | FP16 | 2 | 1 | 30.00 | 0.94 | 1.88 | 14.17 | 5.62 | 52.61 | 172.61 | 125.62 | 52.61 | 73.02 | 2.388 |
| E-0186 | 16 | 2 | FP16 | 2 | 2 | 30.00 | 0.94 | 1.88 | 14.17 | 5.62 | 52.61 | 172.61 | 251.25 | 105.22 | 73.02 | 2.388 |
| E-0187 | 16 | 2 | FP16 | 3 | 0 | 45.00 | 1.41 | 2.81 | 21.26 | 8.44 | 78.91 | 258.91 | 0.00 | 0.00 | 109.52 | 2.388 |
| E-0188 | 16 | 2 | FP16 | 3 | 1 | 45.00 | 1.41 | 2.81 | 21.26 | 8.44 | 78.91 | 258.91 | 188.44 | 78.91 | 109.52 | 2.388 |
| E-0189 | 16 | 2 | FP16 | 3 | 2 | 45.00 | 1.41 | 2.81 | 21.26 | 8.44 | 78.91 | 258.91 | 376.88 | 157.83 | 109.52 | 2.388 |
| E-0190 | 16 | 2 | FP32 | 1 | 0 | 15.00 | 0.94 | 1.88 | 14.12 | 2.81 | 34.74 | 94.74 | 0.00 | 0.00 | 28.07 | 1.808 |
| E-0191 | 16 | 2 | FP32 | 1 | 1 | 15.00 | 0.94 | 1.88 | 14.12 | 2.81 | 34.74 | 94.74 | 62.81 | 34.74 | 28.07 | 1.808 |
| E-0192 | 16 | 2 | FP32 | 1 | 2 | 15.00 | 0.94 | 1.88 | 14.12 | 2.81 | 34.74 | 94.74 | 125.62 | 69.48 | 28.07 | 1.808 |
| E-0193 | 16 | 2 | FP32 | 2 | 0 | 30.00 | 1.88 | 3.75 | 28.23 | 5.62 | 69.48 | 189.48 | 0.00 | 0.00 | 56.14 | 1.808 |
| E-0194 | 16 | 2 | FP32 | 2 | 1 | 30.00 | 1.88 | 3.75 | 28.23 | 5.62 | 69.48 | 189.48 | 125.62 | 69.48 | 56.14 | 1.808 |
| E-0195 | 16 | 2 | FP32 | 2 | 2 | 30.00 | 1.88 | 3.75 | 28.23 | 5.62 | 69.48 | 189.48 | 251.25 | 138.97 | 56.14 | 1.808 |
| E-0196 | 16 | 2 | FP32 | 3 | 0 | 45.00 | 2.81 | 5.62 | 42.35 | 8.44 | 104.23 | 284.23 | 0.00 | 0.00 | 84.21 | 1.808 |
| E-0197 | 16 | 2 | FP32 | 3 | 1 | 45.00 | 2.81 | 5.62 | 42.35 | 8.44 | 104.23 | 284.23 | 188.44 | 104.23 | 84.21 | 1.808 |
| E-0198 | 16 | 2 | FP32 | 3 | 2 | 45.00 | 2.81 | 5.62 | 42.35 | 8.44 | 104.23 | 284.23 | 376.88 | 208.45 | 84.21 | 1.808 |
| E-0199 | 16 | 4 | FP16 | 1 | 0 | 15.00 | 0.47 | 1.88 | 7.09 | 2.81 | 27.24 | 87.24 | 0.00 | 0.00 | 35.57 | 2.306 |
| E-0200 | 16 | 4 | FP16 | 1 | 1 | 15.00 | 0.47 | 1.88 | 7.09 | 2.81 | 27.24 | 87.24 | 62.81 | 27.24 | 35.57 | 2.306 |
| E-0201 | 16 | 4 | FP16 | 1 | 2 | 15.00 | 0.47 | 1.88 | 7.09 | 2.81 | 27.24 | 87.24 | 125.62 | 54.48 | 35.57 | 2.306 |
| E-0202 | 16 | 4 | FP16 | 2 | 0 | 30.00 | 0.94 | 3.75 | 14.17 | 5.62 | 54.48 | 174.48 | 0.00 | 0.00 | 71.14 | 2.306 |
| E-0203 | 16 | 4 | FP16 | 2 | 1 | 30.00 | 0.94 | 3.75 | 14.17 | 5.62 | 54.48 | 174.48 | 125.62 | 54.48 | 71.14 | 2.306 |
| E-0204 | 16 | 4 | FP16 | 2 | 2 | 30.00 | 0.94 | 3.75 | 14.17 | 5.62 | 54.48 | 174.48 | 251.25 | 108.97 | 71.14 | 2.306 |
| E-0205 | 16 | 4 | FP16 | 3 | 0 | 45.00 | 1.41 | 5.62 | 21.26 | 8.44 | 81.73 | 261.73 | 0.00 | 0.00 | 106.71 | 2.306 |
| E-0206 | 16 | 4 | FP16 | 3 | 1 | 45.00 | 1.41 | 5.62 | 21.26 | 8.44 | 81.73 | 261.73 | 188.44 | 81.73 | 106.71 | 2.306 |
| E-0207 | 16 | 4 | FP16 | 3 | 2 | 45.00 | 1.41 | 5.62 | 21.26 | 8.44 | 81.73 | 261.73 | 376.88 | 163.45 | 106.71 | 2.306 |
| E-0208 | 16 | 4 | FP32 | 1 | 0 | 15.00 | 0.94 | 3.75 | 14.12 | 2.81 | 36.62 | 96.62 | 0.00 | 0.00 | 26.20 | 1.715 |
| E-0209 | 16 | 4 | FP32 | 1 | 1 | 15.00 | 0.94 | 3.75 | 14.12 | 2.81 | 36.62 | 96.62 | 62.81 | 36.62 | 26.20 | 1.715 |
| E-0210 | 16 | 4 | FP32 | 1 | 2 | 15.00 | 0.94 | 3.75 | 14.12 | 2.81 | 36.62 | 96.62 | 125.62 | 73.23 | 26.20 | 1.715 |
| E-0211 | 16 | 4 | FP32 | 2 | 0 | 30.00 | 1.88 | 7.50 | 28.23 | 5.62 | 73.23 | 193.23 | 0.00 | 0.00 | 52.39 | 1.715 |
| E-0212 | 16 | 4 | FP32 | 2 | 1 | 30.00 | 1.88 | 7.50 | 28.23 | 5.62 | 73.23 | 193.23 | 125.62 | 73.23 | 52.39 | 1.715 |
| E-0213 | 16 | 4 | FP32 | 2 | 2 | 30.00 | 1.88 | 7.50 | 28.23 | 5.62 | 73.23 | 193.23 | 251.25 | 146.47 | 52.39 | 1.715 |
| E-0214 | 16 | 4 | FP32 | 3 | 0 | 45.00 | 2.81 | 11.25 | 42.35 | 8.44 | 109.85 | 289.85 | 0.00 | 0.00 | 78.59 | 1.715 |
| E-0215 | 16 | 4 | FP32 | 3 | 1 | 45.00 | 2.81 | 11.25 | 42.35 | 8.44 | 109.85 | 289.85 | 188.44 | 109.85 | 78.59 | 1.715 |
| E-0216 | 16 | 4 | FP32 | 3 | 2 | 45.00 | 2.81 | 11.25 | 42.35 | 8.44 | 109.85 | 289.85 | 376.88 | 219.70 | 78.59 | 1.715 |
| E-0217 | 32 | 0 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.00 | 14.64 | 2.81 | 32.93 | 92.93 | 0.00 | 0.00 | 29.89 | 1.908 |
| E-0218 | 32 | 0 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.00 | 14.64 | 2.81 | 32.93 | 92.93 | 62.81 | 32.93 | 29.89 | 1.908 |
| E-0219 | 32 | 0 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.00 | 14.64 | 2.81 | 32.93 | 92.93 | 125.62 | 65.85 | 29.89 | 1.908 |
| E-0220 | 32 | 0 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.00 | 29.29 | 5.62 | 65.85 | 185.85 | 0.00 | 0.00 | 59.77 | 1.908 |
| E-0221 | 32 | 0 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.00 | 29.29 | 5.62 | 65.85 | 185.85 | 125.62 | 65.85 | 59.77 | 1.908 |
| E-0222 | 32 | 0 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.00 | 29.29 | 5.62 | 65.85 | 185.85 | 251.25 | 131.70 | 59.77 | 1.908 |
| E-0223 | 32 | 0 | FP16 | 3 | 0 | 45.00 | 1.41 | 0.00 | 43.93 | 8.44 | 98.78 | 278.78 | 0.00 | 0.00 | 89.66 | 1.908 |
| E-0224 | 32 | 0 | FP16 | 3 | 1 | 45.00 | 1.41 | 0.00 | 43.93 | 8.44 | 98.78 | 278.78 | 188.44 | 98.78 | 89.66 | 1.908 |
| E-0225 | 32 | 0 | FP16 | 3 | 2 | 45.00 | 1.41 | 0.00 | 43.93 | 8.44 | 98.78 | 278.78 | 376.88 | 197.56 | 89.66 | 1.908 |
| E-0226 | 32 | 0 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.00 | 29.18 | 2.81 | 47.93 | 107.93 | 0.00 | 0.00 | 14.89 | 1.311 |
| E-0227 | 32 | 0 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.00 | 29.18 | 2.81 | 47.93 | 107.93 | 62.81 | 47.93 | 14.89 | 1.311 |
| E-0228 | 32 | 0 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.00 | 29.18 | 2.81 | 47.93 | 107.93 | 125.62 | 95.85 | 14.89 | 1.311 |
| E-0229 | 32 | 0 | FP32 | 2 | 0 | 30.00 | 1.88 | 0.00 | 58.35 | 5.62 | 95.85 | 215.85 | 0.00 | 0.00 | 29.77 | 1.311 |
| E-0230 | 32 | 0 | FP32 | 2 | 1 | 30.00 | 1.88 | 0.00 | 58.35 | 5.62 | 95.85 | 215.85 | 125.62 | 95.85 | 29.77 | 1.311 |
| E-0231 | 32 | 0 | FP32 | 2 | 2 | 30.00 | 1.88 | 0.00 | 58.35 | 5.62 | 95.85 | 215.85 | 251.25 | 191.70 | 29.77 | 1.311 |
| E-0232 | 32 | 0 | FP32 | 3 | 0 | 45.00 | 2.81 | 0.00 | 87.53 | 8.44 | 143.78 | 323.78 | 0.00 | 0.00 | 44.66 | 1.311 |
| E-0233 | 32 | 0 | FP32 | 3 | 1 | 45.00 | 2.81 | 0.00 | 87.53 | 8.44 | 143.78 | 323.78 | 188.44 | 143.78 | 44.66 | 1.311 |
| E-0234 | 32 | 0 | FP32 | 3 | 2 | 45.00 | 2.81 | 0.00 | 87.53 | 8.44 | 143.78 | 323.78 | 376.88 | 287.56 | 44.66 | 1.311 |
| E-0235 | 32 | 1 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.47 | 14.64 | 2.81 | 33.39 | 93.39 | 0.00 | 0.00 | 29.42 | 1.881 |
| E-0236 | 32 | 1 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.47 | 14.64 | 2.81 | 33.39 | 93.39 | 62.81 | 33.39 | 29.42 | 1.881 |
| E-0237 | 32 | 1 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.47 | 14.64 | 2.81 | 33.39 | 93.39 | 125.62 | 66.79 | 29.42 | 1.881 |
| E-0238 | 32 | 1 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.94 | 29.29 | 5.62 | 66.79 | 186.79 | 0.00 | 0.00 | 58.84 | 1.881 |
| E-0239 | 32 | 1 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.94 | 29.29 | 5.62 | 66.79 | 186.79 | 125.62 | 66.79 | 58.84 | 1.881 |
| E-0240 | 32 | 1 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.94 | 29.29 | 5.62 | 66.79 | 186.79 | 251.25 | 133.58 | 58.84 | 1.881 |
| E-0241 | 32 | 1 | FP16 | 3 | 0 | 45.00 | 1.41 | 1.41 | 43.93 | 8.44 | 100.18 | 280.18 | 0.00 | 0.00 | 88.25 | 1.881 |
| E-0242 | 32 | 1 | FP16 | 3 | 1 | 45.00 | 1.41 | 1.41 | 43.93 | 8.44 | 100.18 | 280.18 | 188.44 | 100.18 | 88.25 | 1.881 |
| E-0243 | 32 | 1 | FP16 | 3 | 2 | 45.00 | 1.41 | 1.41 | 43.93 | 8.44 | 100.18 | 280.18 | 376.88 | 200.37 | 88.25 | 1.881 |
| E-0244 | 32 | 1 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.94 | 29.18 | 2.81 | 48.86 | 108.86 | 0.00 | 0.00 | 13.95 | 1.285 |
| E-0245 | 32 | 1 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.94 | 29.18 | 2.81 | 48.86 | 108.86 | 62.81 | 48.86 | 13.95 | 1.285 |
| E-0246 | 32 | 1 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.94 | 29.18 | 2.81 | 48.86 | 108.86 | 125.62 | 97.73 | 13.95 | 1.285 |
| E-0247 | 32 | 1 | FP32 | 2 | 0 | 30.00 | 1.88 | 1.88 | 58.35 | 5.62 | 97.73 | 217.73 | 0.00 | 0.00 | 27.90 | 1.285 |
| E-0248 | 32 | 1 | FP32 | 2 | 1 | 30.00 | 1.88 | 1.88 | 58.35 | 5.62 | 97.73 | 217.73 | 125.62 | 97.73 | 27.90 | 1.285 |
| E-0249 | 32 | 1 | FP32 | 2 | 2 | 30.00 | 1.88 | 1.88 | 58.35 | 5.62 | 97.73 | 217.73 | 251.25 | 195.45 | 27.90 | 1.285 |
| E-0250 | 32 | 1 | FP32 | 3 | 0 | 45.00 | 2.81 | 2.81 | 87.53 | 8.44 | 146.59 | 326.59 | 0.00 | 0.00 | 41.85 | 1.285 |
| E-0251 | 32 | 1 | FP32 | 3 | 1 | 45.00 | 2.81 | 2.81 | 87.53 | 8.44 | 146.59 | 326.59 | 188.44 | 146.59 | 41.85 | 1.285 |
| E-0252 | 32 | 1 | FP32 | 3 | 2 | 45.00 | 2.81 | 2.81 | 87.53 | 8.44 | 146.59 | 326.59 | 376.88 | 293.18 | 41.85 | 1.285 |
| E-0253 | 32 | 2 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.94 | 14.64 | 2.81 | 33.86 | 93.86 | 0.00 | 0.00 | 28.95 | 1.855 |
| E-0254 | 32 | 2 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.94 | 14.64 | 2.81 | 33.86 | 93.86 | 62.81 | 33.86 | 28.95 | 1.855 |
| E-0255 | 32 | 2 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.94 | 14.64 | 2.81 | 33.86 | 93.86 | 125.62 | 67.73 | 28.95 | 1.855 |
| E-0256 | 32 | 2 | FP16 | 2 | 0 | 30.00 | 0.94 | 1.88 | 29.29 | 5.62 | 67.73 | 187.73 | 0.00 | 0.00 | 57.90 | 1.855 |
| E-0257 | 32 | 2 | FP16 | 2 | 1 | 30.00 | 0.94 | 1.88 | 29.29 | 5.62 | 67.73 | 187.73 | 125.62 | 67.73 | 57.90 | 1.855 |
| E-0258 | 32 | 2 | FP16 | 2 | 2 | 30.00 | 0.94 | 1.88 | 29.29 | 5.62 | 67.73 | 187.73 | 251.25 | 135.45 | 57.90 | 1.855 |
| E-0259 | 32 | 2 | FP16 | 3 | 0 | 45.00 | 1.41 | 2.81 | 43.93 | 8.44 | 101.59 | 281.59 | 0.00 | 0.00 | 86.85 | 1.855 |
| E-0260 | 32 | 2 | FP16 | 3 | 1 | 45.00 | 1.41 | 2.81 | 43.93 | 8.44 | 101.59 | 281.59 | 188.44 | 101.59 | 86.85 | 1.855 |
| E-0261 | 32 | 2 | FP16 | 3 | 2 | 45.00 | 1.41 | 2.81 | 43.93 | 8.44 | 101.59 | 281.59 | 376.88 | 203.18 | 86.85 | 1.855 |
| E-0262 | 32 | 2 | FP32 | 1 | 0 | 15.00 | 0.94 | 1.88 | 29.18 | 2.81 | 49.80 | 109.80 | 0.00 | 0.00 | 13.01 | 1.261 |
| E-0263 | 32 | 2 | FP32 | 1 | 1 | 15.00 | 0.94 | 1.88 | 29.18 | 2.81 | 49.80 | 109.80 | 62.81 | 49.80 | 13.01 | 1.261 |
| E-0264 | 32 | 2 | FP32 | 1 | 2 | 15.00 | 0.94 | 1.88 | 29.18 | 2.81 | 49.80 | 109.80 | 125.62 | 99.60 | 13.01 | 1.261 |
| E-0265 | 32 | 2 | FP32 | 2 | 0 | 30.00 | 1.88 | 3.75 | 58.35 | 5.62 | 99.60 | 219.60 | 0.00 | 0.00 | 26.02 | 1.261 |
| E-0266 | 32 | 2 | FP32 | 2 | 1 | 30.00 | 1.88 | 3.75 | 58.35 | 5.62 | 99.60 | 219.60 | 125.62 | 99.60 | 26.02 | 1.261 |
| E-0267 | 32 | 2 | FP32 | 2 | 2 | 30.00 | 1.88 | 3.75 | 58.35 | 5.62 | 99.60 | 219.60 | 251.25 | 199.20 | 26.02 | 1.261 |
| E-0268 | 32 | 2 | FP32 | 3 | 0 | 45.00 | 2.81 | 5.62 | 87.53 | 8.44 | 149.40 | 329.40 | 0.00 | 0.00 | 39.03 | 1.261 |
| E-0269 | 32 | 2 | FP32 | 3 | 1 | 45.00 | 2.81 | 5.62 | 87.53 | 8.44 | 149.40 | 329.40 | 188.44 | 149.40 | 39.03 | 1.261 |
| E-0270 | 32 | 2 | FP32 | 3 | 2 | 45.00 | 2.81 | 5.62 | 87.53 | 8.44 | 149.40 | 329.40 | 376.88 | 298.81 | 39.03 | 1.261 |
| E-0271 | 32 | 4 | FP16 | 1 | 0 | 15.00 | 0.47 | 1.88 | 14.64 | 2.81 | 34.80 | 94.80 | 0.00 | 0.00 | 28.01 | 1.805 |
| E-0272 | 32 | 4 | FP16 | 1 | 1 | 15.00 | 0.47 | 1.88 | 14.64 | 2.81 | 34.80 | 94.80 | 62.81 | 34.80 | 28.01 | 1.805 |
| E-0273 | 32 | 4 | FP16 | 1 | 2 | 15.00 | 0.47 | 1.88 | 14.64 | 2.81 | 34.80 | 94.80 | 125.62 | 69.60 | 28.01 | 1.805 |
| E-0274 | 32 | 4 | FP16 | 2 | 0 | 30.00 | 0.94 | 3.75 | 29.29 | 5.62 | 69.60 | 189.60 | 0.00 | 0.00 | 56.02 | 1.805 |
| E-0275 | 32 | 4 | FP16 | 2 | 1 | 30.00 | 0.94 | 3.75 | 29.29 | 5.62 | 69.60 | 189.60 | 125.62 | 69.60 | 56.02 | 1.805 |
| E-0276 | 32 | 4 | FP16 | 2 | 2 | 30.00 | 0.94 | 3.75 | 29.29 | 5.62 | 69.60 | 189.60 | 251.25 | 139.20 | 56.02 | 1.805 |
| E-0277 | 32 | 4 | FP16 | 3 | 0 | 45.00 | 1.41 | 5.62 | 43.93 | 8.44 | 104.40 | 284.40 | 0.00 | 0.00 | 84.03 | 1.805 |
| E-0278 | 32 | 4 | FP16 | 3 | 1 | 45.00 | 1.41 | 5.62 | 43.93 | 8.44 | 104.40 | 284.40 | 188.44 | 104.40 | 84.03 | 1.805 |
| E-0279 | 32 | 4 | FP16 | 3 | 2 | 45.00 | 1.41 | 5.62 | 43.93 | 8.44 | 104.40 | 284.40 | 376.88 | 208.81 | 84.03 | 1.805 |
| E-0280 | 32 | 4 | FP32 | 1 | 0 | 15.00 | 0.94 | 3.75 | 29.18 | 2.81 | 51.68 | 111.68 | 0.00 | 0.00 | 11.14 | 1.216 |
| E-0281 | 32 | 4 | FP32 | 1 | 1 | 15.00 | 0.94 | 3.75 | 29.18 | 2.81 | 51.68 | 111.68 | 62.81 | 51.68 | 11.14 | 1.216 |
| E-0282 | 32 | 4 | FP32 | 1 | 2 | 15.00 | 0.94 | 3.75 | 29.18 | 2.81 | 51.68 | 111.68 | 125.62 | 103.35 | 11.14 | 1.216 |
| E-0283 | 32 | 4 | FP32 | 2 | 0 | 30.00 | 1.88 | 7.50 | 58.35 | 5.62 | 103.35 | 223.35 | 0.00 | 0.00 | 22.27 | 1.216 |
| E-0284 | 32 | 4 | FP32 | 2 | 1 | 30.00 | 1.88 | 7.50 | 58.35 | 5.62 | 103.35 | 223.35 | 125.62 | 103.35 | 22.27 | 1.216 |
| E-0285 | 32 | 4 | FP32 | 2 | 2 | 30.00 | 1.88 | 7.50 | 58.35 | 5.62 | 103.35 | 223.35 | 251.25 | 206.70 | 22.27 | 1.216 |
| E-0286 | 32 | 4 | FP32 | 3 | 0 | 45.00 | 2.81 | 11.25 | 87.53 | 8.44 | 155.03 | 335.03 | 0.00 | 0.00 | 33.41 | 1.216 |
| E-0287 | 32 | 4 | FP32 | 3 | 1 | 45.00 | 2.81 | 11.25 | 87.53 | 8.44 | 155.03 | 335.03 | 188.44 | 155.03 | 33.41 | 1.216 |
| E-0288 | 32 | 4 | FP32 | 3 | 2 | 45.00 | 2.81 | 11.25 | 87.53 | 8.44 | 155.03 | 335.03 | 376.88 | 310.06 | 33.41 | 1.216 |
| E-0289 | 64 | 0 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.00 | 29.76 | 2.81 | 48.04 | 108.04 | 0.00 | 0.00 | 14.77 | 1.307 |
| E-0290 | 64 | 0 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.00 | 29.76 | 2.81 | 48.04 | 108.04 | 62.81 | 48.04 | 14.77 | 1.307 |
| E-0291 | 64 | 0 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.00 | 29.76 | 2.81 | 48.04 | 108.04 | 125.62 | 96.09 | 14.77 | 1.307 |
| E-0292 | 64 | 0 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.00 | 59.52 | 5.62 | 96.09 | 216.09 | 0.00 | 0.00 | 29.54 | 1.307 |
| E-0293 | 64 | 0 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.00 | 59.52 | 5.62 | 96.09 | 216.09 | 125.62 | 96.09 | 29.54 | 1.307 |
| E-0294 | 64 | 0 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.00 | 59.52 | 5.62 | 96.09 | 216.09 | 251.25 | 192.17 | 29.54 | 1.307 |
| E-0295 | 64 | 0 | FP16 | 3 | 0 | 45.00 | 1.41 | 0.00 | 89.29 | 8.44 | 144.13 | 324.13 | 0.00 | 0.00 | 44.31 | 1.307 |
| E-0296 | 64 | 0 | FP16 | 3 | 1 | 45.00 | 1.41 | 0.00 | 89.29 | 8.44 | 144.13 | 324.13 | 188.44 | 144.13 | 44.31 | 1.307 |
| E-0297 | 64 | 0 | FP16 | 3 | 2 | 45.00 | 1.41 | 0.00 | 89.29 | 8.44 | 144.13 | 324.13 | 376.88 | 288.26 | 44.31 | 1.307 |
| E-0298 | 64 | 0 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.00 | 59.29 | 2.81 | 78.04 | 138.04 | 0.00 | 0.00 | -15.23 | 0.805 |
| E-0299 | 64 | 0 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.00 | 59.29 | 2.81 | 78.04 | 138.04 | 62.81 | 78.04 | -15.23 | 0.805 |
| E-0300 | 64 | 0 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.00 | 59.29 | 2.81 | 78.04 | 138.04 | 125.62 | 156.09 | -15.23 | 0.805 |
| E-0301 | 64 | 0 | FP32 | 2 | 0 | 30.00 | 1.88 | 0.00 | 118.59 | 5.62 | 156.09 | 276.09 | 0.00 | 0.00 | -30.46 | 0.805 |
| E-0302 | 64 | 0 | FP32 | 2 | 1 | 30.00 | 1.88 | 0.00 | 118.59 | 5.62 | 156.09 | 276.09 | 125.62 | 156.09 | -30.46 | 0.805 |
| E-0303 | 64 | 0 | FP32 | 2 | 2 | 30.00 | 1.88 | 0.00 | 118.59 | 5.62 | 156.09 | 276.09 | 251.25 | 312.17 | -30.46 | 0.805 |
| E-0304 | 64 | 0 | FP32 | 3 | 0 | 45.00 | 2.81 | 0.00 | 177.88 | 8.44 | 234.13 | 414.13 | 0.00 | 0.00 | -45.69 | 0.805 |
| E-0305 | 64 | 0 | FP32 | 3 | 1 | 45.00 | 2.81 | 0.00 | 177.88 | 8.44 | 234.13 | 414.13 | 188.44 | 234.13 | -45.69 | 0.805 |
| E-0306 | 64 | 0 | FP32 | 3 | 2 | 45.00 | 2.81 | 0.00 | 177.88 | 8.44 | 234.13 | 414.13 | 376.88 | 468.26 | -45.69 | 0.805 |
| E-0307 | 64 | 1 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.47 | 29.76 | 2.81 | 48.51 | 108.51 | 0.00 | 0.00 | 14.30 | 1.295 |
| E-0308 | 64 | 1 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.47 | 29.76 | 2.81 | 48.51 | 108.51 | 62.81 | 48.51 | 14.30 | 1.295 |
| E-0309 | 64 | 1 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.47 | 29.76 | 2.81 | 48.51 | 108.51 | 125.62 | 97.02 | 14.30 | 1.295 |
| E-0310 | 64 | 1 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.94 | 59.52 | 5.62 | 97.02 | 217.02 | 0.00 | 0.00 | 28.60 | 1.295 |
| E-0311 | 64 | 1 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.94 | 59.52 | 5.62 | 97.02 | 217.02 | 125.62 | 97.02 | 28.60 | 1.295 |
| E-0312 | 64 | 1 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.94 | 59.52 | 5.62 | 97.02 | 217.02 | 251.25 | 194.05 | 28.60 | 1.295 |
| E-0313 | 64 | 1 | FP16 | 3 | 0 | 45.00 | 1.41 | 1.41 | 89.29 | 8.44 | 145.54 | 325.54 | 0.00 | 0.00 | 42.90 | 1.295 |
| E-0314 | 64 | 1 | FP16 | 3 | 1 | 45.00 | 1.41 | 1.41 | 89.29 | 8.44 | 145.54 | 325.54 | 188.44 | 145.54 | 42.90 | 1.295 |
| E-0315 | 64 | 1 | FP16 | 3 | 2 | 45.00 | 1.41 | 1.41 | 89.29 | 8.44 | 145.54 | 325.54 | 376.88 | 291.07 | 42.90 | 1.295 |
| E-0316 | 64 | 1 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.94 | 59.29 | 2.81 | 78.98 | 138.98 | 0.00 | 0.00 | -16.17 | 0.795 |
| E-0317 | 64 | 1 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.94 | 59.29 | 2.81 | 78.98 | 138.98 | 62.81 | 78.98 | -16.17 | 0.795 |
| E-0318 | 64 | 1 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.94 | 59.29 | 2.81 | 78.98 | 138.98 | 125.62 | 157.96 | -16.17 | 0.795 |
| E-0319 | 64 | 1 | FP32 | 2 | 0 | 30.00 | 1.88 | 1.88 | 118.59 | 5.62 | 157.96 | 277.96 | 0.00 | 0.00 | -32.34 | 0.795 |
| E-0320 | 64 | 1 | FP32 | 2 | 1 | 30.00 | 1.88 | 1.88 | 118.59 | 5.62 | 157.96 | 277.96 | 125.62 | 157.96 | -32.34 | 0.795 |
| E-0321 | 64 | 1 | FP32 | 2 | 2 | 30.00 | 1.88 | 1.88 | 118.59 | 5.62 | 157.96 | 277.96 | 251.25 | 315.92 | -32.34 | 0.795 |
| E-0322 | 64 | 1 | FP32 | 3 | 0 | 45.00 | 2.81 | 2.81 | 177.88 | 8.44 | 236.94 | 416.94 | 0.00 | 0.00 | -48.50 | 0.795 |
| E-0323 | 64 | 1 | FP32 | 3 | 1 | 45.00 | 2.81 | 2.81 | 177.88 | 8.44 | 236.94 | 416.94 | 188.44 | 236.94 | -48.50 | 0.795 |
| E-0324 | 64 | 1 | FP32 | 3 | 2 | 45.00 | 2.81 | 2.81 | 177.88 | 8.44 | 236.94 | 416.94 | 376.88 | 473.88 | -48.50 | 0.795 |
| E-0325 | 64 | 2 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.94 | 29.76 | 2.81 | 48.98 | 108.98 | 0.00 | 0.00 | 13.83 | 1.282 |
| E-0326 | 64 | 2 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.94 | 29.76 | 2.81 | 48.98 | 108.98 | 62.81 | 48.98 | 13.83 | 1.282 |
| E-0327 | 64 | 2 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.94 | 29.76 | 2.81 | 48.98 | 108.98 | 125.62 | 97.96 | 13.83 | 1.282 |
| E-0328 | 64 | 2 | FP16 | 2 | 0 | 30.00 | 0.94 | 1.88 | 59.52 | 5.62 | 97.96 | 217.96 | 0.00 | 0.00 | 27.66 | 1.282 |
| E-0329 | 64 | 2 | FP16 | 2 | 1 | 30.00 | 0.94 | 1.88 | 59.52 | 5.62 | 97.96 | 217.96 | 125.62 | 97.96 | 27.66 | 1.282 |
| E-0330 | 64 | 2 | FP16 | 2 | 2 | 30.00 | 0.94 | 1.88 | 59.52 | 5.62 | 97.96 | 217.96 | 251.25 | 195.92 | 27.66 | 1.282 |
| E-0331 | 64 | 2 | FP16 | 3 | 0 | 45.00 | 1.41 | 2.81 | 89.29 | 8.44 | 146.94 | 326.94 | 0.00 | 0.00 | 41.50 | 1.282 |
| E-0332 | 64 | 2 | FP16 | 3 | 1 | 45.00 | 1.41 | 2.81 | 89.29 | 8.44 | 146.94 | 326.94 | 188.44 | 146.94 | 41.50 | 1.282 |
| E-0333 | 64 | 2 | FP16 | 3 | 2 | 45.00 | 1.41 | 2.81 | 89.29 | 8.44 | 146.94 | 326.94 | 376.88 | 293.88 | 41.50 | 1.282 |
| E-0334 | 64 | 2 | FP32 | 1 | 0 | 15.00 | 0.94 | 1.88 | 59.29 | 2.81 | 79.92 | 139.92 | 0.00 | 0.00 | -17.11 | 0.786 |
| E-0335 | 64 | 2 | FP32 | 1 | 1 | 15.00 | 0.94 | 1.88 | 59.29 | 2.81 | 79.92 | 139.92 | 62.81 | 79.92 | -17.11 | 0.786 |
| E-0336 | 64 | 2 | FP32 | 1 | 2 | 15.00 | 0.94 | 1.88 | 59.29 | 2.81 | 79.92 | 139.92 | 125.62 | 159.84 | -17.11 | 0.786 |
| E-0337 | 64 | 2 | FP32 | 2 | 0 | 30.00 | 1.88 | 3.75 | 118.59 | 5.62 | 159.84 | 279.84 | 0.00 | 0.00 | -34.21 | 0.786 |
| E-0338 | 64 | 2 | FP32 | 2 | 1 | 30.00 | 1.88 | 3.75 | 118.59 | 5.62 | 159.84 | 279.84 | 125.62 | 159.84 | -34.21 | 0.786 |
| E-0339 | 64 | 2 | FP32 | 2 | 2 | 30.00 | 1.88 | 3.75 | 118.59 | 5.62 | 159.84 | 279.84 | 251.25 | 319.67 | -34.21 | 0.786 |
| E-0340 | 64 | 2 | FP32 | 3 | 0 | 45.00 | 2.81 | 5.62 | 177.88 | 8.44 | 239.75 | 419.75 | 0.00 | 0.00 | -51.32 | 0.786 |
| E-0341 | 64 | 2 | FP32 | 3 | 1 | 45.00 | 2.81 | 5.62 | 177.88 | 8.44 | 239.75 | 419.75 | 188.44 | 239.75 | -51.32 | 0.786 |
| E-0342 | 64 | 2 | FP32 | 3 | 2 | 45.00 | 2.81 | 5.62 | 177.88 | 8.44 | 239.75 | 419.75 | 376.88 | 479.51 | -51.32 | 0.786 |
| E-0343 | 64 | 4 | FP16 | 1 | 0 | 15.00 | 0.47 | 1.88 | 29.76 | 2.81 | 49.92 | 109.92 | 0.00 | 0.00 | 12.89 | 1.258 |
| E-0344 | 64 | 4 | FP16 | 1 | 1 | 15.00 | 0.47 | 1.88 | 29.76 | 2.81 | 49.92 | 109.92 | 62.81 | 49.92 | 12.89 | 1.258 |
| E-0345 | 64 | 4 | FP16 | 1 | 2 | 15.00 | 0.47 | 1.88 | 29.76 | 2.81 | 49.92 | 109.92 | 125.62 | 99.84 | 12.89 | 1.258 |
| E-0346 | 64 | 4 | FP16 | 2 | 0 | 30.00 | 0.94 | 3.75 | 59.52 | 5.62 | 99.84 | 219.84 | 0.00 | 0.00 | 25.79 | 1.258 |
| E-0347 | 64 | 4 | FP16 | 2 | 1 | 30.00 | 0.94 | 3.75 | 59.52 | 5.62 | 99.84 | 219.84 | 125.62 | 99.84 | 25.79 | 1.258 |
| E-0348 | 64 | 4 | FP16 | 2 | 2 | 30.00 | 0.94 | 3.75 | 59.52 | 5.62 | 99.84 | 219.84 | 251.25 | 199.67 | 25.79 | 1.258 |
| E-0349 | 64 | 4 | FP16 | 3 | 0 | 45.00 | 1.41 | 5.62 | 89.29 | 8.44 | 149.75 | 329.75 | 0.00 | 0.00 | 38.68 | 1.258 |
| E-0350 | 64 | 4 | FP16 | 3 | 1 | 45.00 | 1.41 | 5.62 | 89.29 | 8.44 | 149.75 | 329.75 | 188.44 | 149.75 | 38.68 | 1.258 |
| E-0351 | 64 | 4 | FP16 | 3 | 2 | 45.00 | 1.41 | 5.62 | 89.29 | 8.44 | 149.75 | 329.75 | 376.88 | 299.51 | 38.68 | 1.258 |
| E-0352 | 64 | 4 | FP32 | 1 | 0 | 15.00 | 0.94 | 3.75 | 59.29 | 2.81 | 81.79 | 141.79 | 0.00 | 0.00 | -18.98 | 0.768 |
| E-0353 | 64 | 4 | FP32 | 1 | 1 | 15.00 | 0.94 | 3.75 | 59.29 | 2.81 | 81.79 | 141.79 | 62.81 | 81.79 | -18.98 | 0.768 |
| E-0354 | 64 | 4 | FP32 | 1 | 2 | 15.00 | 0.94 | 3.75 | 59.29 | 2.81 | 81.79 | 141.79 | 125.62 | 163.59 | -18.98 | 0.768 |
| E-0355 | 64 | 4 | FP32 | 2 | 0 | 30.00 | 1.88 | 7.50 | 118.59 | 5.62 | 163.59 | 283.59 | 0.00 | 0.00 | -37.96 | 0.768 |
| E-0356 | 64 | 4 | FP32 | 2 | 1 | 30.00 | 1.88 | 7.50 | 118.59 | 5.62 | 163.59 | 283.59 | 125.62 | 163.59 | -37.96 | 0.768 |
| E-0357 | 64 | 4 | FP32 | 2 | 2 | 30.00 | 1.88 | 7.50 | 118.59 | 5.62 | 163.59 | 283.59 | 251.25 | 327.17 | -37.96 | 0.768 |
| E-0358 | 64 | 4 | FP32 | 3 | 0 | 45.00 | 2.81 | 11.25 | 177.88 | 8.44 | 245.38 | 425.38 | 0.00 | 0.00 | -56.94 | 0.768 |
| E-0359 | 64 | 4 | FP32 | 3 | 1 | 45.00 | 2.81 | 11.25 | 177.88 | 8.44 | 245.38 | 425.38 | 188.44 | 245.38 | -56.94 | 0.768 |
| E-0360 | 64 | 4 | FP32 | 3 | 2 | 45.00 | 2.81 | 11.25 | 177.88 | 8.44 | 245.38 | 425.38 | 376.88 | 490.76 | -56.94 | 0.768 |
| E-0361 | 128 | 0 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.00 | 60.00 | 2.81 | 78.28 | 138.28 | 0.00 | 0.00 | -15.47 | 0.802 |
| E-0362 | 128 | 0 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.00 | 60.00 | 2.81 | 78.28 | 138.28 | 62.81 | 78.28 | -15.47 | 0.802 |
| E-0363 | 128 | 0 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.00 | 60.00 | 2.81 | 78.28 | 138.28 | 125.62 | 156.56 | -15.47 | 0.802 |
| E-0364 | 128 | 0 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.00 | 119.99 | 5.62 | 156.56 | 276.56 | 0.00 | 0.00 | -30.93 | 0.802 |
| E-0365 | 128 | 0 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.00 | 119.99 | 5.62 | 156.56 | 276.56 | 125.62 | 156.56 | -30.93 | 0.802 |
| E-0366 | 128 | 0 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.00 | 119.99 | 5.62 | 156.56 | 276.56 | 251.25 | 313.11 | -30.93 | 0.802 |
| E-0367 | 128 | 0 | FP16 | 3 | 0 | 45.00 | 1.41 | 0.00 | 179.99 | 8.44 | 234.83 | 414.83 | 0.00 | 0.00 | -46.40 | 0.802 |
| E-0368 | 128 | 0 | FP16 | 3 | 1 | 45.00 | 1.41 | 0.00 | 179.99 | 8.44 | 234.83 | 414.83 | 188.44 | 234.83 | -46.40 | 0.802 |
| E-0369 | 128 | 0 | FP16 | 3 | 2 | 45.00 | 1.41 | 0.00 | 179.99 | 8.44 | 234.83 | 414.83 | 376.88 | 469.67 | -46.40 | 0.802 |
| E-0370 | 128 | 0 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.00 | 119.53 | 2.81 | 138.28 | 198.28 | 0.00 | 0.00 | -75.47 | 0.454 |
| E-0371 | 128 | 0 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.00 | 119.53 | 2.81 | 138.28 | 198.28 | 62.81 | 138.28 | -75.47 | 0.454 |
| E-0372 | 128 | 0 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.00 | 119.53 | 2.81 | 138.28 | 198.28 | 125.62 | 276.56 | -75.47 | 0.454 |
| E-0373 | 128 | 0 | FP32 | 2 | 0 | 30.00 | 1.88 | 0.00 | 239.06 | 5.62 | 276.56 | 396.56 | 0.00 | 0.00 | -150.93 | 0.454 |
| E-0374 | 128 | 0 | FP32 | 2 | 1 | 30.00 | 1.88 | 0.00 | 239.06 | 5.62 | 276.56 | 396.56 | 125.62 | 276.56 | -150.93 | 0.454 |
| E-0375 | 128 | 0 | FP32 | 2 | 2 | 30.00 | 1.88 | 0.00 | 239.06 | 5.62 | 276.56 | 396.56 | 251.25 | 553.11 | -150.93 | 0.454 |
| E-0376 | 128 | 0 | FP32 | 3 | 0 | 45.00 | 2.81 | 0.00 | 358.58 | 8.44 | 414.83 | 594.83 | 0.00 | 0.00 | -226.40 | 0.454 |
| E-0377 | 128 | 0 | FP32 | 3 | 1 | 45.00 | 2.81 | 0.00 | 358.58 | 8.44 | 414.83 | 594.83 | 188.44 | 414.83 | -226.40 | 0.454 |
| E-0378 | 128 | 0 | FP32 | 3 | 2 | 45.00 | 2.81 | 0.00 | 358.58 | 8.44 | 414.83 | 594.83 | 376.88 | 829.67 | -226.40 | 0.454 |
| E-0379 | 128 | 1 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.47 | 60.00 | 2.81 | 78.75 | 138.75 | 0.00 | 0.00 | -15.93 | 0.798 |
| E-0380 | 128 | 1 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.47 | 60.00 | 2.81 | 78.75 | 138.75 | 62.81 | 78.75 | -15.93 | 0.798 |
| E-0381 | 128 | 1 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.47 | 60.00 | 2.81 | 78.75 | 138.75 | 125.62 | 157.49 | -15.93 | 0.798 |
| E-0382 | 128 | 1 | FP16 | 2 | 0 | 30.00 | 0.94 | 0.94 | 119.99 | 5.62 | 157.49 | 277.49 | 0.00 | 0.00 | -31.87 | 0.798 |
| E-0383 | 128 | 1 | FP16 | 2 | 1 | 30.00 | 0.94 | 0.94 | 119.99 | 5.62 | 157.49 | 277.49 | 125.62 | 157.49 | -31.87 | 0.798 |
| E-0384 | 128 | 1 | FP16 | 2 | 2 | 30.00 | 0.94 | 0.94 | 119.99 | 5.62 | 157.49 | 277.49 | 251.25 | 314.99 | -31.87 | 0.798 |
| E-0385 | 128 | 1 | FP16 | 3 | 0 | 45.00 | 1.41 | 1.41 | 179.99 | 8.44 | 236.24 | 416.24 | 0.00 | 0.00 | -47.80 | 0.798 |
| E-0386 | 128 | 1 | FP16 | 3 | 1 | 45.00 | 1.41 | 1.41 | 179.99 | 8.44 | 236.24 | 416.24 | 188.44 | 236.24 | -47.80 | 0.798 |
| E-0387 | 128 | 1 | FP16 | 3 | 2 | 45.00 | 1.41 | 1.41 | 179.99 | 8.44 | 236.24 | 416.24 | 376.88 | 472.48 | -47.80 | 0.798 |
| E-0388 | 128 | 1 | FP32 | 1 | 0 | 15.00 | 0.94 | 0.94 | 119.53 | 2.81 | 139.22 | 199.22 | 0.00 | 0.00 | -76.40 | 0.451 |
| E-0389 | 128 | 1 | FP32 | 1 | 1 | 15.00 | 0.94 | 0.94 | 119.53 | 2.81 | 139.22 | 199.22 | 62.81 | 139.22 | -76.40 | 0.451 |
| E-0390 | 128 | 1 | FP32 | 1 | 2 | 15.00 | 0.94 | 0.94 | 119.53 | 2.81 | 139.22 | 199.22 | 125.62 | 278.43 | -76.40 | 0.451 |
| E-0391 | 128 | 1 | FP32 | 2 | 0 | 30.00 | 1.88 | 1.88 | 239.06 | 5.62 | 278.43 | 398.43 | 0.00 | 0.00 | -152.81 | 0.451 |
| E-0392 | 128 | 1 | FP32 | 2 | 1 | 30.00 | 1.88 | 1.88 | 239.06 | 5.62 | 278.43 | 398.43 | 125.62 | 278.43 | -152.81 | 0.451 |
| E-0393 | 128 | 1 | FP32 | 2 | 2 | 30.00 | 1.88 | 1.88 | 239.06 | 5.62 | 278.43 | 398.43 | 251.25 | 556.86 | -152.81 | 0.451 |
| E-0394 | 128 | 1 | FP32 | 3 | 0 | 45.00 | 2.81 | 2.81 | 358.58 | 8.44 | 417.65 | 597.65 | 0.00 | 0.00 | -229.21 | 0.451 |
| E-0395 | 128 | 1 | FP32 | 3 | 1 | 45.00 | 2.81 | 2.81 | 358.58 | 8.44 | 417.65 | 597.65 | 188.44 | 417.65 | -229.21 | 0.451 |
| E-0396 | 128 | 1 | FP32 | 3 | 2 | 45.00 | 2.81 | 2.81 | 358.58 | 8.44 | 417.65 | 597.65 | 376.88 | 835.29 | -229.21 | 0.451 |
| E-0397 | 128 | 2 | FP16 | 1 | 0 | 15.00 | 0.47 | 0.94 | 60.00 | 2.81 | 79.22 | 139.22 | 0.00 | 0.00 | -16.40 | 0.793 |
| E-0398 | 128 | 2 | FP16 | 1 | 1 | 15.00 | 0.47 | 0.94 | 60.00 | 2.81 | 79.22 | 139.22 | 62.81 | 79.22 | -16.40 | 0.793 |
| E-0399 | 128 | 2 | FP16 | 1 | 2 | 15.00 | 0.47 | 0.94 | 60.00 | 2.81 | 79.22 | 139.22 | 125.62 | 158.43 | -16.40 | 0.793 |
| E-0400 | 128 | 2 | FP16 | 2 | 0 | 30.00 | 0.94 | 1.88 | 119.99 | 5.62 | 158.43 | 278.43 | 0.00 | 0.00 | -32.81 | 0.793 |
| E-0401 | 128 | 2 | FP16 | 2 | 1 | 30.00 | 0.94 | 1.88 | 119.99 | 5.62 | 158.43 | 278.43 | 125.62 | 158.43 | -32.81 | 0.793 |
| E-0402 | 128 | 2 | FP16 | 2 | 2 | 30.00 | 0.94 | 1.88 | 119.99 | 5.62 | 158.43 | 278.43 | 251.25 | 316.86 | -32.81 | 0.793 |
| E-0403 | 128 | 2 | FP16 | 3 | 0 | 45.00 | 1.41 | 2.81 | 179.99 | 8.44 | 237.65 | 417.65 | 0.00 | 0.00 | -49.21 | 0.793 |
| E-0404 | 128 | 2 | FP16 | 3 | 1 | 45.00 | 1.41 | 2.81 | 179.99 | 8.44 | 237.65 | 417.65 | 188.44 | 237.65 | -49.21 | 0.793 |
| E-0405 | 128 | 2 | FP16 | 3 | 2 | 45.00 | 1.41 | 2.81 | 179.99 | 8.44 | 237.65 | 417.65 | 376.88 | 475.29 | -49.21 | 0.793 |
| E-0406 | 128 | 2 | FP32 | 1 | 0 | 15.00 | 0.94 | 1.88 | 119.53 | 2.81 | 140.15 | 200.15 | 0.00 | 0.00 | -77.34 | 0.448 |
| E-0407 | 128 | 2 | FP32 | 1 | 1 | 15.00 | 0.94 | 1.88 | 119.53 | 2.81 | 140.15 | 200.15 | 62.81 | 140.15 | -77.34 | 0.448 |
| E-0408 | 128 | 2 | FP32 | 1 | 2 | 15.00 | 0.94 | 1.88 | 119.53 | 2.81 | 140.15 | 200.15 | 125.62 | 280.31 | -77.34 | 0.448 |
| E-0409 | 128 | 2 | FP32 | 2 | 0 | 30.00 | 1.88 | 3.75 | 239.06 | 5.62 | 280.31 | 400.31 | 0.00 | 0.00 | -154.68 | 0.448 |
| E-0410 | 128 | 2 | FP32 | 2 | 1 | 30.00 | 1.88 | 3.75 | 239.06 | 5.62 | 280.31 | 400.31 | 125.62 | 280.31 | -154.68 | 0.448 |
| E-0411 | 128 | 2 | FP32 | 2 | 2 | 30.00 | 1.88 | 3.75 | 239.06 | 5.62 | 280.31 | 400.31 | 251.25 | 560.61 | -154.68 | 0.448 |
| E-0412 | 128 | 2 | FP32 | 3 | 0 | 45.00 | 2.81 | 5.62 | 358.58 | 8.44 | 420.46 | 600.46 | 0.00 | 0.00 | -232.02 | 0.448 |
| E-0413 | 128 | 2 | FP32 | 3 | 1 | 45.00 | 2.81 | 5.62 | 358.58 | 8.44 | 420.46 | 600.46 | 188.44 | 420.46 | -232.02 | 0.448 |
| E-0414 | 128 | 2 | FP32 | 3 | 2 | 45.00 | 2.81 | 5.62 | 358.58 | 8.44 | 420.46 | 600.46 | 376.88 | 840.92 | -232.02 | 0.448 |
| E-0415 | 128 | 4 | FP16 | 1 | 0 | 15.00 | 0.47 | 1.88 | 60.00 | 2.81 | 80.15 | 140.15 | 0.00 | 0.00 | -17.34 | 0.784 |
| E-0416 | 128 | 4 | FP16 | 1 | 1 | 15.00 | 0.47 | 1.88 | 60.00 | 2.81 | 80.15 | 140.15 | 62.81 | 80.15 | -17.34 | 0.784 |
| E-0417 | 128 | 4 | FP16 | 1 | 2 | 15.00 | 0.47 | 1.88 | 60.00 | 2.81 | 80.15 | 140.15 | 125.62 | 160.31 | -17.34 | 0.784 |
| E-0418 | 128 | 4 | FP16 | 2 | 0 | 30.00 | 0.94 | 3.75 | 119.99 | 5.62 | 160.31 | 280.31 | 0.00 | 0.00 | -34.68 | 0.784 |
| E-0419 | 128 | 4 | FP16 | 2 | 1 | 30.00 | 0.94 | 3.75 | 119.99 | 5.62 | 160.31 | 280.31 | 125.62 | 160.31 | -34.68 | 0.784 |
| E-0420 | 128 | 4 | FP16 | 2 | 2 | 30.00 | 0.94 | 3.75 | 119.99 | 5.62 | 160.31 | 280.31 | 251.25 | 320.61 | -34.68 | 0.784 |
| E-0421 | 128 | 4 | FP16 | 3 | 0 | 45.00 | 1.41 | 5.62 | 179.99 | 8.44 | 240.46 | 420.46 | 0.00 | 0.00 | -52.02 | 0.784 |
| E-0422 | 128 | 4 | FP16 | 3 | 1 | 45.00 | 1.41 | 5.62 | 179.99 | 8.44 | 240.46 | 420.46 | 188.44 | 240.46 | -52.02 | 0.784 |
| E-0423 | 128 | 4 | FP16 | 3 | 2 | 45.00 | 1.41 | 5.62 | 179.99 | 8.44 | 240.46 | 420.46 | 376.88 | 480.92 | -52.02 | 0.784 |
| E-0424 | 128 | 4 | FP32 | 1 | 0 | 15.00 | 0.94 | 3.75 | 119.53 | 2.81 | 142.03 | 202.03 | 0.00 | 0.00 | -79.22 | 0.442 |
| E-0425 | 128 | 4 | FP32 | 1 | 1 | 15.00 | 0.94 | 3.75 | 119.53 | 2.81 | 142.03 | 202.03 | 62.81 | 142.03 | -79.22 | 0.442 |
| E-0426 | 128 | 4 | FP32 | 1 | 2 | 15.00 | 0.94 | 3.75 | 119.53 | 2.81 | 142.03 | 202.03 | 125.62 | 284.06 | -79.22 | 0.442 |
| E-0427 | 128 | 4 | FP32 | 2 | 0 | 30.00 | 1.88 | 7.50 | 239.06 | 5.62 | 284.06 | 404.06 | 0.00 | 0.00 | -158.43 | 0.442 |
| E-0428 | 128 | 4 | FP32 | 2 | 1 | 30.00 | 1.88 | 7.50 | 239.06 | 5.62 | 284.06 | 404.06 | 125.62 | 284.06 | -158.43 | 0.442 |
| E-0429 | 128 | 4 | FP32 | 2 | 2 | 30.00 | 1.88 | 7.50 | 239.06 | 5.62 | 284.06 | 404.06 | 251.25 | 568.11 | -158.43 | 0.442 |
| E-0430 | 128 | 4 | FP32 | 3 | 0 | 45.00 | 2.81 | 11.25 | 358.58 | 8.44 | 426.08 | 606.08 | 0.00 | 0.00 | -237.65 | 0.442 |
| E-0431 | 128 | 4 | FP32 | 3 | 1 | 45.00 | 2.81 | 11.25 | 358.58 | 8.44 | 426.08 | 606.08 | 188.44 | 426.08 | -237.65 | 0.442 |
| E-0432 | 128 | 4 | FP32 | 3 | 2 | 45.00 | 2.81 | 11.25 | 358.58 | 8.44 | 426.08 | 606.08 | 376.88 | 852.17 | -237.65 | 0.442 |

W 越大，窗口内读写 journal 与 matvec term 代价越大。大 W/FP32 journal 可能比 native state 更大；这不是失败数据，而是排除无意义工作区的理由。对于 128×128 状态，按 head 逐步 commit 的 FP32 scratch 最少还需 65536 B/head；多 head 同时 materialize 则按并发数增加。若启用 native snapshots 或保留 mirror，不能拿 `repr MiB` 当实际 VRAM。
### E.2 一个长生成需要多少次窗口量化（从边界开始）
| 场景 | W | 接受token | 起始journal长度 | boundary commits | 结束journal长度 | 每次commit均摊token | head级commit次数 | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E-Q001 | 4 | 512 | 0 | 128 | 0 | 4.00 | 122880 | 拒绝guess不计入t |
| E-Q002 | 4 | 512 | 1 | 128 | 1 | 4.00 | 122880 | 拒绝guess不计入t |
| E-Q003 | 4 | 4096 | 0 | 1024 | 0 | 4.00 | 983040 | 拒绝guess不计入t |
| E-Q004 | 4 | 4096 | 1 | 1024 | 1 | 4.00 | 983040 | 拒绝guess不计入t |
| E-Q005 | 4 | 8192 | 0 | 2048 | 0 | 4.00 | 1966080 | 拒绝guess不计入t |
| E-Q006 | 4 | 8192 | 1 | 2048 | 1 | 4.00 | 1966080 | 拒绝guess不计入t |
| E-Q007 | 4 | 32768 | 0 | 8192 | 0 | 4.00 | 7864320 | 拒绝guess不计入t |
| E-Q008 | 4 | 32768 | 1 | 8192 | 1 | 4.00 | 7864320 | 拒绝guess不计入t |
| E-Q009 | 4 | 65536 | 0 | 16384 | 0 | 4.00 | 15728640 | 拒绝guess不计入t |
| E-Q010 | 4 | 65536 | 1 | 16384 | 1 | 4.00 | 15728640 | 拒绝guess不计入t |
| E-Q011 | 8 | 512 | 0 | 64 | 0 | 8.00 | 61440 | 拒绝guess不计入t |
| E-Q012 | 8 | 512 | 1 | 64 | 1 | 8.00 | 61440 | 拒绝guess不计入t |
| E-Q013 | 8 | 4096 | 0 | 512 | 0 | 8.00 | 491520 | 拒绝guess不计入t |
| E-Q014 | 8 | 4096 | 1 | 512 | 1 | 8.00 | 491520 | 拒绝guess不计入t |
| E-Q015 | 8 | 8192 | 0 | 1024 | 0 | 8.00 | 983040 | 拒绝guess不计入t |
| E-Q016 | 8 | 8192 | 1 | 1024 | 1 | 8.00 | 983040 | 拒绝guess不计入t |
| E-Q017 | 8 | 32768 | 0 | 4096 | 0 | 8.00 | 3932160 | 拒绝guess不计入t |
| E-Q018 | 8 | 32768 | 1 | 4096 | 1 | 8.00 | 3932160 | 拒绝guess不计入t |
| E-Q019 | 8 | 65536 | 0 | 8192 | 0 | 8.00 | 7864320 | 拒绝guess不计入t |
| E-Q020 | 8 | 65536 | 1 | 8192 | 1 | 8.00 | 7864320 | 拒绝guess不计入t |
| E-Q021 | 16 | 512 | 0 | 32 | 0 | 16.00 | 30720 | 拒绝guess不计入t |
| E-Q022 | 16 | 512 | 1 | 32 | 1 | 16.00 | 30720 | 拒绝guess不计入t |
| E-Q023 | 16 | 4096 | 0 | 256 | 0 | 16.00 | 245760 | 拒绝guess不计入t |
| E-Q024 | 16 | 4096 | 1 | 256 | 1 | 16.00 | 245760 | 拒绝guess不计入t |
| E-Q025 | 16 | 8192 | 0 | 512 | 0 | 16.00 | 491520 | 拒绝guess不计入t |
| E-Q026 | 16 | 8192 | 1 | 512 | 1 | 16.00 | 491520 | 拒绝guess不计入t |
| E-Q027 | 16 | 32768 | 0 | 2048 | 0 | 16.00 | 1966080 | 拒绝guess不计入t |
| E-Q028 | 16 | 32768 | 1 | 2048 | 1 | 16.00 | 1966080 | 拒绝guess不计入t |
| E-Q029 | 16 | 65536 | 0 | 4096 | 0 | 16.00 | 3932160 | 拒绝guess不计入t |
| E-Q030 | 16 | 65536 | 1 | 4096 | 1 | 16.00 | 3932160 | 拒绝guess不计入t |
| E-Q031 | 32 | 512 | 0 | 16 | 0 | 32.00 | 15360 | 拒绝guess不计入t |
| E-Q032 | 32 | 512 | 1 | 16 | 1 | 32.00 | 15360 | 拒绝guess不计入t |
| E-Q033 | 32 | 4096 | 0 | 128 | 0 | 32.00 | 122880 | 拒绝guess不计入t |
| E-Q034 | 32 | 4096 | 1 | 128 | 1 | 32.00 | 122880 | 拒绝guess不计入t |
| E-Q035 | 32 | 8192 | 0 | 256 | 0 | 32.00 | 245760 | 拒绝guess不计入t |
| E-Q036 | 32 | 8192 | 1 | 256 | 1 | 32.00 | 245760 | 拒绝guess不计入t |
| E-Q037 | 32 | 32768 | 0 | 1024 | 0 | 32.00 | 983040 | 拒绝guess不计入t |
| E-Q038 | 32 | 32768 | 1 | 1024 | 1 | 32.00 | 983040 | 拒绝guess不计入t |
| E-Q039 | 32 | 65536 | 0 | 2048 | 0 | 32.00 | 1966080 | 拒绝guess不计入t |
| E-Q040 | 32 | 65536 | 1 | 2048 | 1 | 32.00 | 1966080 | 拒绝guess不计入t |
| E-Q041 | 64 | 512 | 0 | 8 | 0 | 64.00 | 7680 | 拒绝guess不计入t |
| E-Q042 | 64 | 512 | 1 | 8 | 1 | 64.00 | 7680 | 拒绝guess不计入t |
| E-Q043 | 64 | 4096 | 0 | 64 | 0 | 64.00 | 61440 | 拒绝guess不计入t |
| E-Q044 | 64 | 4096 | 1 | 64 | 1 | 64.00 | 61440 | 拒绝guess不计入t |
| E-Q045 | 64 | 8192 | 0 | 128 | 0 | 64.00 | 122880 | 拒绝guess不计入t |
| E-Q046 | 64 | 8192 | 1 | 128 | 1 | 64.00 | 122880 | 拒绝guess不计入t |
| E-Q047 | 64 | 32768 | 0 | 512 | 0 | 64.00 | 491520 | 拒绝guess不计入t |
| E-Q048 | 64 | 32768 | 1 | 512 | 1 | 64.00 | 491520 | 拒绝guess不计入t |
| E-Q049 | 64 | 65536 | 0 | 1024 | 0 | 64.00 | 983040 | 拒绝guess不计入t |
| E-Q050 | 64 | 65536 | 1 | 1024 | 1 | 64.00 | 983040 | 拒绝guess不计入t |
| E-Q051 | 128 | 512 | 0 | 4 | 0 | 128.00 | 3840 | 拒绝guess不计入t |
| E-Q052 | 128 | 512 | 1 | 4 | 1 | 128.00 | 3840 | 拒绝guess不计入t |
| E-Q053 | 128 | 4096 | 0 | 32 | 0 | 128.00 | 30720 | 拒绝guess不计入t |
| E-Q054 | 128 | 4096 | 1 | 32 | 1 | 128.00 | 30720 | 拒绝guess不计入t |
| E-Q055 | 128 | 8192 | 0 | 64 | 0 | 128.00 | 61440 | 拒绝guess不计入t |
| E-Q056 | 128 | 8192 | 1 | 64 | 1 | 128.00 | 61440 | 拒绝guess不计入t |
| E-Q057 | 128 | 32768 | 0 | 256 | 0 | 128.00 | 245760 | 拒绝guess不计入t |
| E-Q058 | 128 | 32768 | 1 | 256 | 1 | 128.00 | 245760 | 拒绝guess不计入t |
| E-Q059 | 128 | 65536 | 0 | 512 | 0 | 128.00 | 491520 | 拒绝guess不计入t |
| E-Q060 | 128 | 65536 | 1 | 512 | 1 | 128.00 | 491520 | 拒绝guess不计入t |

## 附录 F：实现验收登记册（每行未执行，非 PASS）[T]
编号是建议的 fixture/benchmark ID。矩阵以实现中的确切边界为输入，断言包括可计算期望与真实 engine oracle。通过本次小型 CPU oracle 的仅是附录 G 中的 10 项，以下的 HIP、模型、服务用例仍待执行。不要强制在单机一次性跑完整参数网格：先按 P0→P5 顺序运行必需边界，昂贵长档在质量/资源通过后执行。每个 case 需记录 root/upstream/binary/model/profile hash、seed、环境、raw logs、结果与失败归因。
### F.1 SAW 行编码、recorded position 与路径边界
| ID | 层级 | rows | scale group | WHT block | B/层/行 | 本层payload bytes | 输入 | 验收 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F-SC001 | codec CPU/HIP | 1 | 32 | 16 | 576 | 576 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC002 | codec CPU/HIP | 1 | 32 | 32 | 576 | 576 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC003 | codec CPU/HIP | 1 | 32 | 64 | 576 | 576 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC004 | codec CPU/HIP | 1 | 64 | 16 | 544 | 544 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC005 | codec CPU/HIP | 1 | 64 | 32 | 544 | 544 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC006 | codec CPU/HIP | 1 | 64 | 64 | 544 | 544 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC007 | codec CPU/HIP | 1 | 256 | 16 | 520 | 520 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC008 | codec CPU/HIP | 1 | 256 | 32 | 520 | 520 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC009 | codec CPU/HIP | 1 | 256 | 64 | 520 | 520 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC010 | codec CPU/HIP | 2 | 32 | 16 | 576 | 1152 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC011 | codec CPU/HIP | 2 | 32 | 32 | 576 | 1152 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC012 | codec CPU/HIP | 2 | 32 | 64 | 576 | 1152 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC013 | codec CPU/HIP | 2 | 64 | 16 | 544 | 1088 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC014 | codec CPU/HIP | 2 | 64 | 32 | 544 | 1088 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC015 | codec CPU/HIP | 2 | 64 | 64 | 544 | 1088 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC016 | codec CPU/HIP | 2 | 256 | 16 | 520 | 1040 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC017 | codec CPU/HIP | 2 | 256 | 32 | 520 | 1040 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC018 | codec CPU/HIP | 2 | 256 | 64 | 520 | 1040 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC019 | codec CPU/HIP | 31 | 32 | 16 | 576 | 17856 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC020 | codec CPU/HIP | 31 | 32 | 32 | 576 | 17856 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC021 | codec CPU/HIP | 31 | 32 | 64 | 576 | 17856 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC022 | codec CPU/HIP | 31 | 64 | 16 | 544 | 16864 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC023 | codec CPU/HIP | 31 | 64 | 32 | 544 | 16864 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC024 | codec CPU/HIP | 31 | 64 | 64 | 544 | 16864 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC025 | codec CPU/HIP | 31 | 256 | 16 | 520 | 16120 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC026 | codec CPU/HIP | 31 | 256 | 32 | 520 | 16120 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC027 | codec CPU/HIP | 31 | 256 | 64 | 520 | 16120 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC028 | codec CPU/HIP | 32 | 32 | 16 | 576 | 18432 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC029 | codec CPU/HIP | 32 | 32 | 32 | 576 | 18432 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC030 | codec CPU/HIP | 32 | 32 | 64 | 576 | 18432 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC031 | codec CPU/HIP | 32 | 64 | 16 | 544 | 17408 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC032 | codec CPU/HIP | 32 | 64 | 32 | 544 | 17408 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC033 | codec CPU/HIP | 32 | 64 | 64 | 544 | 17408 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC034 | codec CPU/HIP | 32 | 256 | 16 | 520 | 16640 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC035 | codec CPU/HIP | 32 | 256 | 32 | 520 | 16640 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC036 | codec CPU/HIP | 32 | 256 | 64 | 520 | 16640 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC037 | codec CPU/HIP | 33 | 32 | 16 | 576 | 19008 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC038 | codec CPU/HIP | 33 | 32 | 32 | 576 | 19008 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC039 | codec CPU/HIP | 33 | 32 | 64 | 576 | 19008 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC040 | codec CPU/HIP | 33 | 64 | 16 | 544 | 17952 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC041 | codec CPU/HIP | 33 | 64 | 32 | 544 | 17952 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC042 | codec CPU/HIP | 33 | 64 | 64 | 544 | 17952 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC043 | codec CPU/HIP | 33 | 256 | 16 | 520 | 17160 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC044 | codec CPU/HIP | 33 | 256 | 32 | 520 | 17160 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC045 | codec CPU/HIP | 33 | 256 | 64 | 520 | 17160 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC046 | codec CPU/HIP | 127 | 32 | 16 | 576 | 73152 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC047 | codec CPU/HIP | 127 | 32 | 32 | 576 | 73152 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC048 | codec CPU/HIP | 127 | 32 | 64 | 576 | 73152 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC049 | codec CPU/HIP | 127 | 64 | 16 | 544 | 69088 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC050 | codec CPU/HIP | 127 | 64 | 32 | 544 | 69088 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC051 | codec CPU/HIP | 127 | 64 | 64 | 544 | 69088 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC052 | codec CPU/HIP | 127 | 256 | 16 | 520 | 66040 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC053 | codec CPU/HIP | 127 | 256 | 32 | 520 | 66040 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC054 | codec CPU/HIP | 127 | 256 | 64 | 520 | 66040 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC055 | codec CPU/HIP | 128 | 32 | 16 | 576 | 73728 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC056 | codec CPU/HIP | 128 | 32 | 32 | 576 | 73728 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC057 | codec CPU/HIP | 128 | 32 | 64 | 576 | 73728 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC058 | codec CPU/HIP | 128 | 64 | 16 | 544 | 69632 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC059 | codec CPU/HIP | 128 | 64 | 32 | 544 | 69632 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC060 | codec CPU/HIP | 128 | 64 | 64 | 544 | 69632 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC061 | codec CPU/HIP | 128 | 256 | 16 | 520 | 66560 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC062 | codec CPU/HIP | 128 | 256 | 32 | 520 | 66560 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC063 | codec CPU/HIP | 128 | 256 | 64 | 520 | 66560 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC064 | codec CPU/HIP | 129 | 32 | 16 | 576 | 74304 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC065 | codec CPU/HIP | 129 | 32 | 32 | 576 | 74304 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC066 | codec CPU/HIP | 129 | 32 | 64 | 576 | 74304 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC067 | codec CPU/HIP | 129 | 64 | 16 | 544 | 70176 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC068 | codec CPU/HIP | 129 | 64 | 32 | 544 | 70176 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC069 | codec CPU/HIP | 129 | 64 | 64 | 544 | 70176 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC070 | codec CPU/HIP | 129 | 256 | 16 | 520 | 67080 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC071 | codec CPU/HIP | 129 | 256 | 32 | 520 | 67080 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |
| F-SC072 | codec CPU/HIP | 129 | 256 | 64 | 520 | 67080 | FP16 scales；K/V各2物理head；随机/全零/负极值/极小行 | codes/scales按格式oracle；解包无-8；guard不变；相同logical row bytes |

| ID | keys slot0 | active slots | keys slot1(不同) | position path | 配置 | 验收 |
| --- | --- | --- | --- | --- | --- | --- |
| F-SD001 | 1 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD002 | 1 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD003 | 1 | 2 | 1 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD004 | 1 | 2 | 1 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD005 | 31 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD006 | 31 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD007 | 31 | 2 | 30 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD008 | 31 | 2 | 30 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD009 | 32 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD010 | 32 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD011 | 32 | 2 | 31 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD012 | 32 | 2 | 31 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD013 | 33 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD014 | 33 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD015 | 33 | 2 | 32 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD016 | 33 | 2 | 32 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD017 | 127 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD018 | 127 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD019 | 127 | 2 | 126 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD020 | 127 | 2 | 126 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD021 | 128 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD022 | 128 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD023 | 128 | 2 | 127 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD024 | 128 | 2 | 127 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD025 | 129 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD026 | 129 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD027 | 129 | 2 | 128 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD028 | 129 | 2 | 128 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD029 | 511 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD030 | 511 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD031 | 511 | 2 | 510 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD032 | 511 | 2 | 510 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD033 | 512 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD034 | 512 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD035 | 512 | 2 | 511 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD036 | 512 | 2 | 511 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD037 | 513 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD038 | 513 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD039 | 513 | 2 | 512 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD040 | 513 | 2 | 512 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD041 | 4095 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD042 | 4095 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD043 | 4095 | 2 | 4094 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD044 | 4095 | 2 | 4094 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD045 | 4096 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD046 | 4096 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD047 | 4096 | 2 | 4095 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD048 | 4096 | 2 | 4095 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD049 | 4097 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD050 | 4097 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD051 | 4097 | 2 | 4096 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD052 | 4097 | 2 | 4096 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD053 | 8191 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD054 | 8191 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD055 | 8191 | 2 | 8190 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD056 | 8191 | 2 | 8190 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD057 | 8192 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD058 | 8192 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD059 | 8192 | 2 | 8191 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD060 | 8192 | 2 | 8191 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD061 | 8193 | 1 | 0 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD062 | 8193 | 1 | 0 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD063 | 8193 | 2 | 8192 | direct | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |
| F-SD064 | 8193 | 2 | 8192 | recorded | SAW520，真实绝对pos；recorded用device at覆盖host旧pos | 两KV头各映射8Q；same-repr FP64 attention；每seq causal bound；第4097行不得走未验收批量门；无越界 |

### F.2 BFLA budget、尾部保护与因果边界
| ID | 已见N | B | Tq | visible blocks | mandatory | ratio1/4 K | 输入/边界 | 验收 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F-BP001 | 1 | 64 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP002 | 63 | 64 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP003 | 64 | 64 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP004 | 65 | 64 | 8 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP005 | 127 | 64 | 8 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP006 | 128 | 64 | 8 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP007 | 129 | 64 | 8 | 3 | 3 | 3 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP008 | 255 | 64 | 8 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP009 | 256 | 64 | 8 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP010 | 257 | 64 | 8 | 5 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP011 | 511 | 64 | 8 | 8 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP012 | 512 | 64 | 8 | 8 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP013 | 513 | 64 | 8 | 9 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP014 | 4095 | 64 | 8 | 64 | 3 | 16 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP015 | 4096 | 64 | 8 | 64 | 3 | 16 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP016 | 4097 | 64 | 8 | 65 | 3 | 17 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP017 | 1 | 64 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP018 | 63 | 64 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP019 | 64 | 64 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP020 | 65 | 64 | 16 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP021 | 127 | 64 | 16 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP022 | 128 | 64 | 16 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP023 | 129 | 64 | 16 | 3 | 3 | 3 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP024 | 255 | 64 | 16 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP025 | 256 | 64 | 16 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP026 | 257 | 64 | 16 | 5 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP027 | 511 | 64 | 16 | 8 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP028 | 512 | 64 | 16 | 8 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP029 | 513 | 64 | 16 | 9 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP030 | 4095 | 64 | 16 | 64 | 3 | 16 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP031 | 4096 | 64 | 16 | 64 | 3 | 16 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP032 | 4097 | 64 | 16 | 65 | 3 | 17 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP033 | 1 | 64 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP034 | 63 | 64 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP035 | 64 | 64 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP036 | 65 | 64 | 32 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP037 | 127 | 64 | 32 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP038 | 128 | 64 | 32 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP039 | 129 | 64 | 32 | 3 | 3 | 3 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP040 | 255 | 64 | 32 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP041 | 256 | 64 | 32 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP042 | 257 | 64 | 32 | 5 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP043 | 511 | 64 | 32 | 8 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP044 | 512 | 64 | 32 | 8 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP045 | 513 | 64 | 32 | 9 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP046 | 4095 | 64 | 32 | 64 | 3 | 16 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP047 | 4096 | 64 | 32 | 64 | 3 | 16 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP048 | 4097 | 64 | 32 | 65 | 3 | 17 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP049 | 1 | 128 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP050 | 63 | 128 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP051 | 64 | 128 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP052 | 65 | 128 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP053 | 127 | 128 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP054 | 128 | 128 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP055 | 129 | 128 | 8 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP056 | 255 | 128 | 8 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP057 | 256 | 128 | 8 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP058 | 257 | 128 | 8 | 3 | 3 | 3 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP059 | 511 | 128 | 8 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP060 | 512 | 128 | 8 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP061 | 513 | 128 | 8 | 5 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP062 | 4095 | 128 | 8 | 32 | 3 | 8 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP063 | 4096 | 128 | 8 | 32 | 3 | 8 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP064 | 4097 | 128 | 8 | 33 | 3 | 9 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP065 | 1 | 128 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP066 | 63 | 128 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP067 | 64 | 128 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP068 | 65 | 128 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP069 | 127 | 128 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP070 | 128 | 128 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP071 | 129 | 128 | 16 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP072 | 255 | 128 | 16 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP073 | 256 | 128 | 16 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP074 | 257 | 128 | 16 | 3 | 3 | 3 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP075 | 511 | 128 | 16 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP076 | 512 | 128 | 16 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP077 | 513 | 128 | 16 | 5 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP078 | 4095 | 128 | 16 | 32 | 3 | 8 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP079 | 4096 | 128 | 16 | 32 | 3 | 8 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP080 | 4097 | 128 | 16 | 33 | 3 | 9 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP081 | 1 | 128 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP082 | 63 | 128 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP083 | 64 | 128 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP084 | 65 | 128 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP085 | 127 | 128 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP086 | 128 | 128 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP087 | 129 | 128 | 32 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP088 | 255 | 128 | 32 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP089 | 256 | 128 | 32 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP090 | 257 | 128 | 32 | 3 | 3 | 3 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP091 | 511 | 128 | 32 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP092 | 512 | 128 | 32 | 4 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP093 | 513 | 128 | 32 | 5 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP094 | 4095 | 128 | 32 | 32 | 3 | 8 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP095 | 4096 | 128 | 32 | 32 | 3 | 8 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP096 | 4097 | 128 | 32 | 33 | 3 | 9 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP097 | 1 | 256 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP098 | 63 | 256 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP099 | 64 | 256 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP100 | 65 | 256 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP101 | 127 | 256 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP102 | 128 | 256 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP103 | 129 | 256 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP104 | 255 | 256 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP105 | 256 | 256 | 8 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP106 | 257 | 256 | 8 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP107 | 511 | 256 | 8 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP108 | 512 | 256 | 8 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP109 | 513 | 256 | 8 | 3 | 3 | 3 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP110 | 4095 | 256 | 8 | 16 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP111 | 4096 | 256 | 8 | 16 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP112 | 4097 | 256 | 8 | 17 | 3 | 5 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP113 | 1 | 256 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP114 | 63 | 256 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP115 | 64 | 256 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP116 | 65 | 256 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP117 | 127 | 256 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP118 | 128 | 256 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP119 | 129 | 256 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP120 | 255 | 256 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP121 | 256 | 256 | 16 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP122 | 257 | 256 | 16 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP123 | 511 | 256 | 16 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP124 | 512 | 256 | 16 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP125 | 513 | 256 | 16 | 3 | 3 | 3 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP126 | 4095 | 256 | 16 | 16 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP127 | 4096 | 256 | 16 | 16 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP128 | 4097 | 256 | 16 | 17 | 3 | 5 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP129 | 1 | 256 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP130 | 63 | 256 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP131 | 64 | 256 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP132 | 65 | 256 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP133 | 127 | 256 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP134 | 128 | 256 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP135 | 129 | 256 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP136 | 255 | 256 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP137 | 256 | 256 | 32 | 1 | 1 | 1 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP138 | 257 | 256 | 32 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP139 | 511 | 256 | 32 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP140 | 512 | 256 | 32 | 2 | 2 | 2 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP141 | 513 | 256 | 32 | 3 | 3 | 3 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP142 | 4095 | 256 | 32 | 16 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP143 | 4096 | 256 | 32 | 16 | 3 | 4 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |
| F-BP144 | 4097 | 256 | 32 | 17 | 3 | 5 | 最后tile Q不允许访问future，即使block已选；并列score按id | 逐row可见token≤pos+1；mandatory计数；full-support vs dense；不删除history |

### F.3 Hachi 跨层分解、active 与 seal 的数学/生命周期边界
| ID | N | M | rK | rV | A bytes | B bytes | 输入 | 验收 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F-HF001 | 129 | 2 | 16 | 24 | 10320 | 40960 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF002 | 129 | 2 | 32 | 48 | 20640 | 81920 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF003 | 129 | 2 | 64 | 96 | 41280 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF004 | 129 | 4 | 16 | 24 | 10320 | 81920 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF005 | 129 | 4 | 32 | 48 | 20640 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF006 | 129 | 4 | 64 | 96 | 41280 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF007 | 129 | 8 | 16 | 24 | 10320 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF008 | 129 | 8 | 32 | 48 | 20640 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF009 | 129 | 8 | 64 | 96 | 41280 | 655360 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF010 | 512 | 2 | 16 | 24 | 40960 | 40960 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF011 | 512 | 2 | 32 | 48 | 81920 | 81920 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF012 | 512 | 2 | 64 | 96 | 163840 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF013 | 512 | 2 | 128 | 192 | 327680 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF014 | 512 | 4 | 16 | 24 | 40960 | 81920 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF015 | 512 | 4 | 32 | 48 | 81920 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF016 | 512 | 4 | 64 | 96 | 163840 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF017 | 512 | 4 | 128 | 192 | 327680 | 655360 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF018 | 512 | 8 | 16 | 24 | 40960 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF019 | 512 | 8 | 32 | 48 | 81920 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF020 | 512 | 8 | 64 | 96 | 163840 | 655360 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF021 | 512 | 8 | 128 | 192 | 327680 | 1310720 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF022 | 1024 | 2 | 16 | 24 | 81920 | 40960 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF023 | 1024 | 2 | 32 | 48 | 163840 | 81920 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF024 | 1024 | 2 | 64 | 96 | 327680 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF025 | 1024 | 2 | 128 | 192 | 655360 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF026 | 1024 | 4 | 16 | 24 | 81920 | 81920 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF027 | 1024 | 4 | 32 | 48 | 163840 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF028 | 1024 | 4 | 64 | 96 | 327680 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF029 | 1024 | 4 | 128 | 192 | 655360 | 655360 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF030 | 1024 | 8 | 16 | 24 | 81920 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF031 | 1024 | 8 | 32 | 48 | 163840 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF032 | 1024 | 8 | 64 | 96 | 327680 | 655360 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF033 | 1024 | 8 | 128 | 192 | 655360 | 1310720 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF034 | 8192 | 2 | 16 | 24 | 655360 | 40960 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF035 | 8192 | 2 | 32 | 48 | 1310720 | 81920 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF036 | 8192 | 2 | 64 | 96 | 2621440 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF037 | 8192 | 2 | 128 | 192 | 5242880 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF038 | 8192 | 4 | 16 | 24 | 655360 | 81920 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF039 | 8192 | 4 | 32 | 48 | 1310720 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF040 | 8192 | 4 | 64 | 96 | 2621440 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF041 | 8192 | 4 | 128 | 192 | 5242880 | 655360 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF042 | 8192 | 8 | 16 | 24 | 655360 | 163840 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF043 | 8192 | 8 | 32 | 48 | 1310720 | 327680 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF044 | 8192 | 8 | 64 | 96 | 2621440 | 655360 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |
| F-HF045 | 8192 | 8 | 128 | 192 | 5242880 | 1310720 | fixed rank synthetic X（满足rank）；noncontiguous head IDs；选择乱序logical ids | A/B维度及byte正确；选行AB与完整AB一致；preRoPE恢复后用logical positions；sign不要求相等 |

| ID | N | κ | I | 事务 | 历史最大active | 期望 | 证据 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F-HL001 | 127 | 128 | 8 | reject-before-refresh | 127 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL002 | 127 | 128 | 8 | accept-through-refresh | 127 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL003 | 127 | 128 | 8 | cancel-after-factor-audit | 127 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL004 | 127 | 128 | 8 | fork-with-eb-holes | 127 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL005 | 127 | 128 | 32 | reject-before-refresh | 127 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL006 | 127 | 128 | 32 | accept-through-refresh | 127 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL007 | 127 | 128 | 32 | cancel-after-factor-audit | 127 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL008 | 127 | 128 | 32 | fork-with-eb-holes | 127 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL009 | 127 | 4096 | 8 | reject-before-refresh | 127 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL010 | 127 | 4096 | 8 | accept-through-refresh | 127 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL011 | 127 | 4096 | 8 | cancel-after-factor-audit | 127 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL012 | 127 | 4096 | 8 | fork-with-eb-holes | 127 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL013 | 127 | 4096 | 32 | reject-before-refresh | 127 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL014 | 127 | 4096 | 32 | accept-through-refresh | 127 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL015 | 127 | 4096 | 32 | cancel-after-factor-audit | 127 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL016 | 127 | 4096 | 32 | fork-with-eb-holes | 127 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL017 | 128 | 128 | 8 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL018 | 128 | 128 | 8 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL019 | 128 | 128 | 8 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL020 | 128 | 128 | 8 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL021 | 128 | 128 | 32 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL022 | 128 | 128 | 32 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL023 | 128 | 128 | 32 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL024 | 128 | 128 | 32 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL025 | 128 | 4096 | 8 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL026 | 128 | 4096 | 8 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL027 | 128 | 4096 | 8 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL028 | 128 | 4096 | 8 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL029 | 128 | 4096 | 32 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL030 | 128 | 4096 | 32 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL031 | 128 | 4096 | 32 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL032 | 128 | 4096 | 32 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL033 | 129 | 128 | 8 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL034 | 129 | 128 | 8 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL035 | 129 | 128 | 8 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL036 | 129 | 128 | 8 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL037 | 129 | 128 | 32 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL038 | 129 | 128 | 32 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL039 | 129 | 128 | 32 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL040 | 129 | 128 | 32 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL041 | 129 | 4096 | 8 | reject-before-refresh | 129 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL042 | 129 | 4096 | 8 | accept-through-refresh | 129 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL043 | 129 | 4096 | 8 | cancel-after-factor-audit | 129 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL044 | 129 | 4096 | 8 | fork-with-eb-holes | 129 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL045 | 129 | 4096 | 32 | reject-before-refresh | 129 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL046 | 129 | 4096 | 32 | accept-through-refresh | 129 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL047 | 129 | 4096 | 32 | cancel-after-factor-audit | 129 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL048 | 129 | 4096 | 32 | fork-with-eb-holes | 129 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL049 | 4095 | 128 | 8 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL050 | 4095 | 128 | 8 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL051 | 4095 | 128 | 8 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL052 | 4095 | 128 | 8 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL053 | 4095 | 128 | 32 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL054 | 4095 | 128 | 32 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL055 | 4095 | 128 | 32 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL056 | 4095 | 128 | 32 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL057 | 4095 | 4096 | 8 | reject-before-refresh | 4095 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL058 | 4095 | 4096 | 8 | accept-through-refresh | 4095 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL059 | 4095 | 4096 | 8 | cancel-after-factor-audit | 4095 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL060 | 4095 | 4096 | 8 | fork-with-eb-holes | 4095 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL061 | 4095 | 4096 | 32 | reject-before-refresh | 4095 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL062 | 4095 | 4096 | 32 | accept-through-refresh | 4095 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL063 | 4095 | 4096 | 32 | cancel-after-factor-audit | 4095 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL064 | 4095 | 4096 | 32 | fork-with-eb-holes | 4095 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL065 | 4096 | 128 | 8 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL066 | 4096 | 128 | 8 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL067 | 4096 | 128 | 8 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL068 | 4096 | 128 | 8 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL069 | 4096 | 128 | 32 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL070 | 4096 | 128 | 32 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL071 | 4096 | 128 | 32 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL072 | 4096 | 128 | 32 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL073 | 4096 | 4096 | 8 | reject-before-refresh | 4096 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL074 | 4096 | 4096 | 8 | accept-through-refresh | 4096 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL075 | 4096 | 4096 | 8 | cancel-after-factor-audit | 4096 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL076 | 4096 | 4096 | 8 | fork-with-eb-holes | 4096 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL077 | 4096 | 4096 | 32 | reject-before-refresh | 4096 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL078 | 4096 | 4096 | 32 | accept-through-refresh | 4096 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL079 | 4096 | 4096 | 32 | cancel-after-factor-audit | 4096 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL080 | 4096 | 4096 | 32 | fork-with-eb-holes | 4096 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL081 | 4097 | 128 | 8 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL082 | 4097 | 128 | 8 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL083 | 4097 | 128 | 8 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL084 | 4097 | 128 | 8 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL085 | 4097 | 128 | 32 | reject-before-refresh | 128 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL086 | 4097 | 128 | 32 | accept-through-refresh | 128 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL087 | 4097 | 128 | 32 | cancel-after-factor-audit | 128 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL088 | 4097 | 128 | 32 | fork-with-eb-holes | 128 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL089 | 4097 | 4096 | 8 | reject-before-refresh | 4096 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL090 | 4097 | 4096 | 8 | accept-through-refresh | 4096 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL091 | 4097 | 4096 | 8 | cancel-after-factor-audit | 4096 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL092 | 4097 | 4096 | 8 | fork-with-eb-holes | 4096 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL093 | 4097 | 4096 | 32 | reject-before-refresh | 4096 | 不推进refresh epoch；old bank与尾部committed ids不变 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL094 | 4097 | 4096 | 32 | accept-through-refresh | 4096 | 仅accepted prefix计数；新bank在commit后publish；旧bank等event再释放 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL095 | 4097 | 4096 | 32 | cancel-after-factor-audit | 4096 | 旧dense仍权威；release新A/B/临时资源；不得残留half manifest | 检查seq/epoch、logical IDs、两bank资源与访问日志 |
| F-HL096 | 4097 | 4096 | 32 | fork-with-eb-holes | 4096 | 共享immutable factors但各自tail/active；EB holes不伪造；fork编辑触发replay或明确拒绝 | 检查seq/epoch、logical IDs、两bank资源与访问日志 |

### F.4 LeapQuant 窗口部分接受的精确相位
| ID | W | 起始journal | offered | kept | reject | 新增commit | 最终journal | 输入 | 验收 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F-LR0001 | 4 | 0 | 1 | 0 | 1 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0002 | 4 | 0 | 1 | 1 | 0 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0003 | 4 | 0 | 2 | 0 | 2 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0004 | 4 | 0 | 2 | 1 | 1 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0005 | 4 | 0 | 2 | 2 | 0 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0006 | 4 | 0 | 4 | 0 | 4 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0007 | 4 | 0 | 4 | 1 | 3 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0008 | 4 | 0 | 4 | 2 | 2 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0009 | 4 | 0 | 4 | 4 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0010 | 4 | 0 | 8 | 0 | 8 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0011 | 4 | 0 | 8 | 1 | 7 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0012 | 4 | 0 | 8 | 2 | 6 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0013 | 4 | 0 | 8 | 8 | 0 | 2 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0014 | 4 | 1 | 1 | 0 | 1 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0015 | 4 | 1 | 1 | 1 | 0 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0016 | 4 | 1 | 2 | 0 | 2 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0017 | 4 | 1 | 2 | 1 | 1 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0018 | 4 | 1 | 2 | 2 | 0 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0019 | 4 | 1 | 4 | 0 | 4 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0020 | 4 | 1 | 4 | 1 | 3 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0021 | 4 | 1 | 4 | 2 | 2 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0022 | 4 | 1 | 4 | 4 | 0 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0023 | 4 | 1 | 8 | 0 | 8 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0024 | 4 | 1 | 8 | 1 | 7 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0025 | 4 | 1 | 8 | 2 | 6 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0026 | 4 | 1 | 8 | 8 | 0 | 2 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0027 | 4 | 2 | 1 | 0 | 1 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0028 | 4 | 2 | 1 | 1 | 0 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0029 | 4 | 2 | 2 | 0 | 2 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0030 | 4 | 2 | 2 | 1 | 1 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0031 | 4 | 2 | 2 | 2 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0032 | 4 | 2 | 4 | 0 | 4 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0033 | 4 | 2 | 4 | 1 | 3 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0034 | 4 | 2 | 4 | 2 | 2 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0035 | 4 | 2 | 4 | 4 | 0 | 1 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0036 | 4 | 2 | 8 | 0 | 8 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0037 | 4 | 2 | 8 | 1 | 7 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0038 | 4 | 2 | 8 | 2 | 6 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0039 | 4 | 2 | 8 | 8 | 0 | 2 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0040 | 4 | 3 | 1 | 0 | 1 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0041 | 4 | 3 | 1 | 1 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0042 | 4 | 3 | 2 | 0 | 2 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0043 | 4 | 3 | 2 | 1 | 1 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0044 | 4 | 3 | 2 | 2 | 0 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0045 | 4 | 3 | 4 | 0 | 4 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0046 | 4 | 3 | 4 | 1 | 3 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0047 | 4 | 3 | 4 | 2 | 2 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0048 | 4 | 3 | 4 | 4 | 0 | 1 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0049 | 4 | 3 | 8 | 0 | 8 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0050 | 4 | 3 | 8 | 1 | 7 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0051 | 4 | 3 | 8 | 2 | 6 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0052 | 4 | 3 | 8 | 8 | 0 | 2 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0053 | 8 | 0 | 1 | 0 | 1 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0054 | 8 | 0 | 1 | 1 | 0 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0055 | 8 | 0 | 2 | 0 | 2 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0056 | 8 | 0 | 2 | 1 | 1 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0057 | 8 | 0 | 2 | 2 | 0 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0058 | 8 | 0 | 4 | 0 | 4 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0059 | 8 | 0 | 4 | 1 | 3 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0060 | 8 | 0 | 4 | 2 | 2 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0061 | 8 | 0 | 4 | 4 | 0 | 0 | 4 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0062 | 8 | 0 | 8 | 0 | 8 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0063 | 8 | 0 | 8 | 1 | 7 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0064 | 8 | 0 | 8 | 2 | 6 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0065 | 8 | 0 | 8 | 8 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0066 | 8 | 1 | 1 | 0 | 1 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0067 | 8 | 1 | 1 | 1 | 0 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0068 | 8 | 1 | 2 | 0 | 2 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0069 | 8 | 1 | 2 | 1 | 1 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0070 | 8 | 1 | 2 | 2 | 0 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0071 | 8 | 1 | 4 | 0 | 4 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0072 | 8 | 1 | 4 | 1 | 3 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0073 | 8 | 1 | 4 | 2 | 2 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0074 | 8 | 1 | 4 | 4 | 0 | 0 | 5 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0075 | 8 | 1 | 8 | 0 | 8 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0076 | 8 | 1 | 8 | 1 | 7 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0077 | 8 | 1 | 8 | 2 | 6 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0078 | 8 | 1 | 8 | 8 | 0 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0079 | 8 | 6 | 1 | 0 | 1 | 0 | 6 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0080 | 8 | 6 | 1 | 1 | 0 | 0 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0081 | 8 | 6 | 2 | 0 | 2 | 0 | 6 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0082 | 8 | 6 | 2 | 1 | 1 | 0 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0083 | 8 | 6 | 2 | 2 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0084 | 8 | 6 | 4 | 0 | 4 | 0 | 6 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0085 | 8 | 6 | 4 | 1 | 3 | 0 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0086 | 8 | 6 | 4 | 2 | 2 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0087 | 8 | 6 | 4 | 4 | 0 | 1 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0088 | 8 | 6 | 8 | 0 | 8 | 0 | 6 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0089 | 8 | 6 | 8 | 1 | 7 | 0 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0090 | 8 | 6 | 8 | 2 | 6 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0091 | 8 | 6 | 8 | 8 | 0 | 1 | 6 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0092 | 8 | 7 | 1 | 0 | 1 | 0 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0093 | 8 | 7 | 1 | 1 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0094 | 8 | 7 | 2 | 0 | 2 | 0 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0095 | 8 | 7 | 2 | 1 | 1 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0096 | 8 | 7 | 2 | 2 | 0 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0097 | 8 | 7 | 4 | 0 | 4 | 0 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0098 | 8 | 7 | 4 | 1 | 3 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0099 | 8 | 7 | 4 | 2 | 2 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0100 | 8 | 7 | 4 | 4 | 0 | 1 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0101 | 8 | 7 | 8 | 0 | 8 | 0 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0102 | 8 | 7 | 8 | 1 | 7 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0103 | 8 | 7 | 8 | 2 | 6 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0104 | 8 | 7 | 8 | 8 | 0 | 1 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0105 | 16 | 0 | 1 | 0 | 1 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0106 | 16 | 0 | 1 | 1 | 0 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0107 | 16 | 0 | 2 | 0 | 2 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0108 | 16 | 0 | 2 | 1 | 1 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0109 | 16 | 0 | 2 | 2 | 0 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0110 | 16 | 0 | 4 | 0 | 4 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0111 | 16 | 0 | 4 | 1 | 3 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0112 | 16 | 0 | 4 | 2 | 2 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0113 | 16 | 0 | 4 | 4 | 0 | 0 | 4 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0114 | 16 | 0 | 8 | 0 | 8 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0115 | 16 | 0 | 8 | 1 | 7 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0116 | 16 | 0 | 8 | 2 | 6 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0117 | 16 | 0 | 8 | 8 | 0 | 0 | 8 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0118 | 16 | 1 | 1 | 0 | 1 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0119 | 16 | 1 | 1 | 1 | 0 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0120 | 16 | 1 | 2 | 0 | 2 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0121 | 16 | 1 | 2 | 1 | 1 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0122 | 16 | 1 | 2 | 2 | 0 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0123 | 16 | 1 | 4 | 0 | 4 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0124 | 16 | 1 | 4 | 1 | 3 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0125 | 16 | 1 | 4 | 2 | 2 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0126 | 16 | 1 | 4 | 4 | 0 | 0 | 5 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0127 | 16 | 1 | 8 | 0 | 8 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0128 | 16 | 1 | 8 | 1 | 7 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0129 | 16 | 1 | 8 | 2 | 6 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0130 | 16 | 1 | 8 | 8 | 0 | 0 | 9 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0131 | 16 | 14 | 1 | 0 | 1 | 0 | 14 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0132 | 16 | 14 | 1 | 1 | 0 | 0 | 15 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0133 | 16 | 14 | 2 | 0 | 2 | 0 | 14 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0134 | 16 | 14 | 2 | 1 | 1 | 0 | 15 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0135 | 16 | 14 | 2 | 2 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0136 | 16 | 14 | 4 | 0 | 4 | 0 | 14 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0137 | 16 | 14 | 4 | 1 | 3 | 0 | 15 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0138 | 16 | 14 | 4 | 2 | 2 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0139 | 16 | 14 | 4 | 4 | 0 | 1 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0140 | 16 | 14 | 8 | 0 | 8 | 0 | 14 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0141 | 16 | 14 | 8 | 1 | 7 | 0 | 15 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0142 | 16 | 14 | 8 | 2 | 6 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0143 | 16 | 14 | 8 | 8 | 0 | 1 | 6 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0144 | 16 | 15 | 1 | 0 | 1 | 0 | 15 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0145 | 16 | 15 | 1 | 1 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0146 | 16 | 15 | 2 | 0 | 2 | 0 | 15 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0147 | 16 | 15 | 2 | 1 | 1 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0148 | 16 | 15 | 2 | 2 | 0 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0149 | 16 | 15 | 4 | 0 | 4 | 0 | 15 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0150 | 16 | 15 | 4 | 1 | 3 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0151 | 16 | 15 | 4 | 2 | 2 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0152 | 16 | 15 | 4 | 4 | 0 | 1 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0153 | 16 | 15 | 8 | 0 | 8 | 0 | 15 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0154 | 16 | 15 | 8 | 1 | 7 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0155 | 16 | 15 | 8 | 2 | 6 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0156 | 16 | 15 | 8 | 8 | 0 | 1 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0157 | 32 | 0 | 1 | 0 | 1 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0158 | 32 | 0 | 1 | 1 | 0 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0159 | 32 | 0 | 2 | 0 | 2 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0160 | 32 | 0 | 2 | 1 | 1 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0161 | 32 | 0 | 2 | 2 | 0 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0162 | 32 | 0 | 4 | 0 | 4 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0163 | 32 | 0 | 4 | 1 | 3 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0164 | 32 | 0 | 4 | 2 | 2 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0165 | 32 | 0 | 4 | 4 | 0 | 0 | 4 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0166 | 32 | 0 | 8 | 0 | 8 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0167 | 32 | 0 | 8 | 1 | 7 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0168 | 32 | 0 | 8 | 2 | 6 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0169 | 32 | 0 | 8 | 8 | 0 | 0 | 8 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0170 | 32 | 1 | 1 | 0 | 1 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0171 | 32 | 1 | 1 | 1 | 0 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0172 | 32 | 1 | 2 | 0 | 2 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0173 | 32 | 1 | 2 | 1 | 1 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0174 | 32 | 1 | 2 | 2 | 0 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0175 | 32 | 1 | 4 | 0 | 4 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0176 | 32 | 1 | 4 | 1 | 3 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0177 | 32 | 1 | 4 | 2 | 2 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0178 | 32 | 1 | 4 | 4 | 0 | 0 | 5 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0179 | 32 | 1 | 8 | 0 | 8 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0180 | 32 | 1 | 8 | 1 | 7 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0181 | 32 | 1 | 8 | 2 | 6 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0182 | 32 | 1 | 8 | 8 | 0 | 0 | 9 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0183 | 32 | 30 | 1 | 0 | 1 | 0 | 30 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0184 | 32 | 30 | 1 | 1 | 0 | 0 | 31 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0185 | 32 | 30 | 2 | 0 | 2 | 0 | 30 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0186 | 32 | 30 | 2 | 1 | 1 | 0 | 31 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0187 | 32 | 30 | 2 | 2 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0188 | 32 | 30 | 4 | 0 | 4 | 0 | 30 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0189 | 32 | 30 | 4 | 1 | 3 | 0 | 31 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0190 | 32 | 30 | 4 | 2 | 2 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0191 | 32 | 30 | 4 | 4 | 0 | 1 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0192 | 32 | 30 | 8 | 0 | 8 | 0 | 30 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0193 | 32 | 30 | 8 | 1 | 7 | 0 | 31 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0194 | 32 | 30 | 8 | 2 | 6 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0195 | 32 | 30 | 8 | 8 | 0 | 1 | 6 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0196 | 32 | 31 | 1 | 0 | 1 | 0 | 31 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0197 | 32 | 31 | 1 | 1 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0198 | 32 | 31 | 2 | 0 | 2 | 0 | 31 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0199 | 32 | 31 | 2 | 1 | 1 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0200 | 32 | 31 | 2 | 2 | 0 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0201 | 32 | 31 | 4 | 0 | 4 | 0 | 31 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0202 | 32 | 31 | 4 | 1 | 3 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0203 | 32 | 31 | 4 | 2 | 2 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0204 | 32 | 31 | 4 | 4 | 0 | 1 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0205 | 32 | 31 | 8 | 0 | 8 | 0 | 31 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0206 | 32 | 31 | 8 | 1 | 7 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0207 | 32 | 31 | 8 | 2 | 6 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0208 | 32 | 31 | 8 | 8 | 0 | 1 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0209 | 64 | 0 | 1 | 0 | 1 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0210 | 64 | 0 | 1 | 1 | 0 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0211 | 64 | 0 | 2 | 0 | 2 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0212 | 64 | 0 | 2 | 1 | 1 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0213 | 64 | 0 | 2 | 2 | 0 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0214 | 64 | 0 | 4 | 0 | 4 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0215 | 64 | 0 | 4 | 1 | 3 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0216 | 64 | 0 | 4 | 2 | 2 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0217 | 64 | 0 | 4 | 4 | 0 | 0 | 4 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0218 | 64 | 0 | 8 | 0 | 8 | 0 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0219 | 64 | 0 | 8 | 1 | 7 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0220 | 64 | 0 | 8 | 2 | 6 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0221 | 64 | 0 | 8 | 8 | 0 | 0 | 8 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0222 | 64 | 1 | 1 | 0 | 1 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0223 | 64 | 1 | 1 | 1 | 0 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0224 | 64 | 1 | 2 | 0 | 2 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0225 | 64 | 1 | 2 | 1 | 1 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0226 | 64 | 1 | 2 | 2 | 0 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0227 | 64 | 1 | 4 | 0 | 4 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0228 | 64 | 1 | 4 | 1 | 3 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0229 | 64 | 1 | 4 | 2 | 2 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0230 | 64 | 1 | 4 | 4 | 0 | 0 | 5 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0231 | 64 | 1 | 8 | 0 | 8 | 0 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0232 | 64 | 1 | 8 | 1 | 7 | 0 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0233 | 64 | 1 | 8 | 2 | 6 | 0 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0234 | 64 | 1 | 8 | 8 | 0 | 0 | 9 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0235 | 64 | 62 | 1 | 0 | 1 | 0 | 62 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0236 | 64 | 62 | 1 | 1 | 0 | 0 | 63 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0237 | 64 | 62 | 2 | 0 | 2 | 0 | 62 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0238 | 64 | 62 | 2 | 1 | 1 | 0 | 63 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0239 | 64 | 62 | 2 | 2 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0240 | 64 | 62 | 4 | 0 | 4 | 0 | 62 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0241 | 64 | 62 | 4 | 1 | 3 | 0 | 63 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0242 | 64 | 62 | 4 | 2 | 2 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0243 | 64 | 62 | 4 | 4 | 0 | 1 | 2 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0244 | 64 | 62 | 8 | 0 | 8 | 0 | 62 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0245 | 64 | 62 | 8 | 1 | 7 | 0 | 63 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0246 | 64 | 62 | 8 | 2 | 6 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0247 | 64 | 62 | 8 | 8 | 0 | 1 | 6 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0248 | 64 | 63 | 1 | 0 | 1 | 0 | 63 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0249 | 64 | 63 | 1 | 1 | 0 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0250 | 64 | 63 | 2 | 0 | 2 | 0 | 63 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0251 | 64 | 63 | 2 | 1 | 1 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0252 | 64 | 63 | 2 | 2 | 0 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0253 | 64 | 63 | 4 | 0 | 4 | 0 | 63 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0254 | 64 | 63 | 4 | 1 | 3 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0255 | 64 | 63 | 4 | 2 | 2 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0256 | 64 | 63 | 4 | 4 | 0 | 1 | 3 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0257 | 64 | 63 | 8 | 0 | 8 | 0 | 63 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0258 | 64 | 63 | 8 | 1 | 7 | 1 | 0 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0259 | 64 | 63 | 8 | 2 | 6 | 1 | 1 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |
| F-LR0260 | 64 | 63 | 8 | 8 | 0 | 1 | 7 | 两个seq分别执行；初始boundary为已验证state | compare no-spec same accepted tokens；boundary/repr/conv exact；拒绝后state不跨epoch |

### F.5 真实模型组合运行矩阵
下表每个场景在 same GGUF、native RoPE、已验证 profile 上执行（512K 单列 YaRN）；实际开关名称在实现确认后写入 manifest，不假定目前 CLI 已支持。`full` 是新 stack；legacy 当前 Turbo/YaRN 需用同 rope 版本做对照。性能以完整 token intervals 和真实 BGEN 为准；长档需先过 admission/峰值/质量。
| ID | profile | max_context | prompt/seq | max_new | 运行形态 | rope | 验收记录 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F-M001 | none/native | 8192 | 7680 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M002 | none/native | 8192 | 7680 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M003 | none/native | 8192 | 8184 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M004 | legacy-turbo4k3v | 8192 | 7680 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M005 | legacy-turbo4k3v | 8192 | 7680 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M006 | legacy-turbo4k3v | 8192 | 8184 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M007 | SAW | 8192 | 7680 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M008 | SAW | 8192 | 7680 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M009 | SAW | 8192 | 8184 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M010 | BFLA-Q8 | 8192 | 7680 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M011 | BFLA-Q8 | 8192 | 7680 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M012 | BFLA-Q8 | 8192 | 8184 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M013 | SAW+BFLA | 8192 | 7680 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M014 | SAW+BFLA | 8192 | 7680 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M015 | SAW+BFLA | 8192 | 8184 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M016 | Hachi+SAW | 8192 | 7680 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M017 | Hachi+SAW | 8192 | 7680 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M018 | Hachi+SAW | 8192 | 8184 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M019 | Leap | 8192 | 7680 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M020 | Leap | 8192 | 7680 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M021 | Leap | 8192 | 8184 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M022 | full | 8192 | 7680 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M023 | full | 8192 | 7680 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M024 | full | 8192 | 8184 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M025 | none/native | 32768 | 32256 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M026 | none/native | 32768 | 32256 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M027 | none/native | 32768 | 32760 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M028 | legacy-turbo4k3v | 32768 | 32256 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M029 | legacy-turbo4k3v | 32768 | 32256 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M030 | legacy-turbo4k3v | 32768 | 32760 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M031 | SAW | 32768 | 32256 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M032 | SAW | 32768 | 32256 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M033 | SAW | 32768 | 32760 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M034 | BFLA-Q8 | 32768 | 32256 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M035 | BFLA-Q8 | 32768 | 32256 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M036 | BFLA-Q8 | 32768 | 32760 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M037 | SAW+BFLA | 32768 | 32256 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M038 | SAW+BFLA | 32768 | 32256 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M039 | SAW+BFLA | 32768 | 32760 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M040 | Hachi+SAW | 32768 | 32256 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M041 | Hachi+SAW | 32768 | 32256 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M042 | Hachi+SAW | 32768 | 32760 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M043 | Leap | 32768 | 32256 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M044 | Leap | 32768 | 32256 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M045 | Leap | 32768 | 32760 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M046 | full | 32768 | 32256 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M047 | full | 32768 | 32256 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M048 | full | 32768 | 32760 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M049 | none/native | 65536 | 65024 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M050 | none/native | 65536 | 65024 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M051 | none/native | 65536 | 65528 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M052 | legacy-turbo4k3v | 65536 | 65024 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M053 | legacy-turbo4k3v | 65536 | 65024 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M054 | legacy-turbo4k3v | 65536 | 65528 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M055 | SAW | 65536 | 65024 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M056 | SAW | 65536 | 65024 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M057 | SAW | 65536 | 65528 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M058 | BFLA-Q8 | 65536 | 65024 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M059 | BFLA-Q8 | 65536 | 65024 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M060 | BFLA-Q8 | 65536 | 65528 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M061 | SAW+BFLA | 65536 | 65024 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M062 | SAW+BFLA | 65536 | 65024 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M063 | SAW+BFLA | 65536 | 65528 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M064 | Hachi+SAW | 65536 | 65024 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M065 | Hachi+SAW | 65536 | 65024 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M066 | Hachi+SAW | 65536 | 65528 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M067 | Leap | 65536 | 65024 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M068 | Leap | 65536 | 65024 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M069 | Leap | 65536 | 65528 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M070 | full | 65536 | 65024 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M071 | full | 65536 | 65024 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M072 | full | 65536 | 65528 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M073 | none/native | 131072 | 130560 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M074 | none/native | 131072 | 130560 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M075 | none/native | 131072 | 131064 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M076 | legacy-turbo4k3v | 131072 | 130560 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M077 | legacy-turbo4k3v | 131072 | 130560 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M078 | legacy-turbo4k3v | 131072 | 131064 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M079 | SAW | 131072 | 130560 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M080 | SAW | 131072 | 130560 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M081 | SAW | 131072 | 131064 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M082 | BFLA-Q8 | 131072 | 130560 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M083 | BFLA-Q8 | 131072 | 130560 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M084 | BFLA-Q8 | 131072 | 131064 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M085 | SAW+BFLA | 131072 | 130560 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M086 | SAW+BFLA | 131072 | 130560 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M087 | SAW+BFLA | 131072 | 131064 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M088 | Hachi+SAW | 131072 | 130560 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M089 | Hachi+SAW | 131072 | 130560 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M090 | Hachi+SAW | 131072 | 131064 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M091 | Leap | 131072 | 130560 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M092 | Leap | 131072 | 130560 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M093 | Leap | 131072 | 131064 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M094 | full | 131072 | 130560 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M095 | full | 131072 | 130560 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M096 | full | 131072 | 131064 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M097 | none/native | 262144 | 261632 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M098 | none/native | 262144 | 261632 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M099 | none/native | 262144 | 262136 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M100 | legacy-turbo4k3v | 262144 | 261632 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M101 | legacy-turbo4k3v | 262144 | 261632 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M102 | legacy-turbo4k3v | 262144 | 262136 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M103 | SAW | 262144 | 261632 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M104 | SAW | 262144 | 261632 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M105 | SAW | 262144 | 262136 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M106 | BFLA-Q8 | 262144 | 261632 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M107 | BFLA-Q8 | 262144 | 261632 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M108 | BFLA-Q8 | 262144 | 262136 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M109 | SAW+BFLA | 262144 | 261632 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M110 | SAW+BFLA | 262144 | 261632 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M111 | SAW+BFLA | 262144 | 262136 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M112 | Hachi+SAW | 262144 | 261632 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M113 | Hachi+SAW | 262144 | 261632 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M114 | Hachi+SAW | 262144 | 262136 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M115 | Leap | 262144 | 261632 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M116 | Leap | 262144 | 261632 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M117 | Leap | 262144 | 262136 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M118 | full | 262144 | 261632 | 512 | single-512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M119 | full | 262144 | 261632 | 512 | BGEN-2x512 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M120 | full | 262144 | 262136 | 8 | full-load-8 | native rope | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M121 | none/native | 524288 | 523776 | 512 | single-512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M122 | none/native | 524288 | 523776 | 512 | BGEN-2x512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M123 | none/native | 524288 | 524280 | 8 | full-load-8 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M124 | legacy-turbo4k3v | 524288 | 523776 | 512 | single-512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M125 | legacy-turbo4k3v | 524288 | 523776 | 512 | BGEN-2x512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M126 | legacy-turbo4k3v | 524288 | 524280 | 8 | full-load-8 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M127 | SAW | 524288 | 523776 | 512 | single-512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M128 | SAW | 524288 | 523776 | 512 | BGEN-2x512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M129 | SAW | 524288 | 524280 | 8 | full-load-8 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M130 | BFLA-Q8 | 524288 | 523776 | 512 | single-512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M131 | BFLA-Q8 | 524288 | 523776 | 512 | BGEN-2x512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M132 | BFLA-Q8 | 524288 | 524280 | 8 | full-load-8 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M133 | SAW+BFLA | 524288 | 523776 | 512 | single-512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M134 | SAW+BFLA | 524288 | 523776 | 512 | BGEN-2x512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M135 | SAW+BFLA | 524288 | 524280 | 8 | full-load-8 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M136 | Hachi+SAW | 524288 | 523776 | 512 | single-512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M137 | Hachi+SAW | 524288 | 523776 | 512 | BGEN-2x512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M138 | Hachi+SAW | 524288 | 524280 | 8 | full-load-8 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M139 | Leap | 524288 | 523776 | 512 | single-512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M140 | Leap | 524288 | 523776 | 512 | BGEN-2x512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M141 | Leap | 524288 | 524280 | 8 | full-load-8 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M142 | full | 524288 | 523776 | 512 | single-512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M143 | full | 524288 | 523776 | 512 | BGEN-2x512 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |
| F-M144 | full | 524288 | 524280 | 8 | full-load-8 | YaRN factor2，同rope基线 | TTFT含seal/replay；全部间隔；资源/专家/quality/period；若未准入记reason而非PASS |

### F.6 持久缓存与服务集成的专项回归
| ID | 责任 | 触发条件 | 期望 | 证据 |
| --- | --- | --- | --- | --- |
| F-X001 | identity | 同row width不同H阶数 | miss/replay，不读错旋转域 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X002 | identity | 同row width不同YaRN factor | miss/replay，不混用position | 真实engine+日志；验证先失败后通过；未执行 |
| F-X003 | identity | 相同model名不同SHA | miss/replay | 真实engine+日志；验证先失败后通过；未执行 |
| F-X004 | identity | tokenizer hash不同 | miss/replay | 真实engine+日志；验证先失败后通过；未执行 |
| F-X005 | archive | 旧Turbo464读新SAW520 | miss，不直接reinterpret | 真实engine+日志；验证先失败后通过；未执行 |
| F-X006 | archive | Hachi factor shape错误 | restore拒绝，old session不变 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X007 | archive | archive截断/section越界 | 具名拒绝，不越界分配 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X008 | archive | EB ids重复/超frontier | 拒绝，不伪造行 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X009 | archive | GDN residual scale非有限 | 拒绝，不污染native | 真实engine+日志；验证先失败后通过；未执行 |
| F-X010 | archive | 保存时取消/磁盘满 | 旧snapshot保留；temp清理 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X011 | session | 用户重用前缀并改末尾 | 可用representation恢复或明确replay | 真实engine+日志；验证先失败后通过；未执行 |
| F-X012 | session | 用户编辑已evict的早期token | replay；不能恢复不存在的原始EB | 真实engine+日志；验证先失败后通过；未执行 |
| F-X013 | session | 不同slot相同pos | 独立seq_generation、K/V/state不串 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X014 | session | fork后一支被释放 | immutable因子仍被另一支安全引用 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X015 | session | bind时graph bank换代 | 等待event并invalidate；无stale ptr | 真实engine+日志；验证先失败后通过；未执行 |
| F-X016 | session | same-engine reopen或地址reuse | fresh generation；清理旧context | 真实engine+日志；验证先失败后通过；未执行 |
| F-X017 | service | 两条真BGEN先后cancel | 只取消指定slot；另一slot仍正常 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X018 | service | prompt+new超过max_context | 请求开始前拒绝，无静默截断 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X019 | service | 前端重启/engine重启 | cache namespace验证；health正确 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X020 | service | 密集请求checkpoint与trim | host RSS/cgroup guard有效；TTFT毛刺对照 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X021 | memory | factorize workspace准入失败 | 不publish；原dense或具名失败 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X022 | memory | refresh第二bank分配失败 | old bank继续有效；按档拒绝/保守路径 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X023 | memory | expert pressure during prefill | 显式弹性/准入；no silent rank change | 真实engine+日志；验证先失败后通过；未执行 |
| F-X024 | selection | new stack+turbo active | install前具名拒绝 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X025 | selection | new stack+dflash2 active | 初版拒绝 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X026 | selection | unsupported ring | 启动或准入前拒绝 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X027 | selection | HERD_MODULES=none | 逐位native；无新seams | 真实engine+日志；验证先失败后通过；未执行 |
| F-X028 | selection | 已编未选的feature | 无行为与layout改变 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X029 | selection | unknown module/config | 原有fail-closed | 真实engine+日志；验证先失败后通过；未执行 |
| F-X030 | selection | 上游symbol漂移 | build/preflight拒绝，不报告已patch | 真实engine+日志；验证先失败后通过；未执行 |
| F-X031 | graph | recorded at变化但host pos相同 | device实际pos决定cache row | 真实engine+日志；验证先失败后通过；未执行 |
| F-X032 | graph | context growth导致重新映射 | graph reader安全；无旧地址 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X033 | quality | 重复prompt/自由生成period异常 | 记录loop/accepted，未预期循环阻止发布 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X034 | quality | 相同token强制输出对比 | 全词表KL/top1，分层报告 | 真实engine+日志；验证先失败后通过；未执行 |
| F-X035 | quality | 多轮NIAH查询转移 | EB恢复限制与active recall单独验收 | 真实engine+日志；验证先失败后通过；未执行 |

所有 F 用例登记为待执行；这里不虚构 GPU、服务或模型测试成功。对重复的参数组合，优先执行形状边界和跨生命周期风险，再依据 profiler 和基线决定完整 sweep。
## 附录 G：独立 CPU 参考验证与来源
### G.1 已执行的 CPU 数学检查
本次在文件生成环境执行 `python3 oracle.py`，依赖 NumPy，随机种子 20261129；没有调用 HIP、下载模型、连接用户 GPU 或修改 repo。代码用于验证本文的数学与候选格式（简化 interleaved RoPE、示例 residual smoothing、reference SVD 等），不是 Sage 实际 kernel 或论文官方实现。其通过结果不能用于宣称四模块可上线。
```text
PASS orthogonal WHT and QK invariance
PASS S4 codes, scale, zero, tiny and overflow
PASS rotated-domain attention and V inverse
PASS stable split softmax, empty split and boundaries
PASS causal support, mandatory union, ties, full support
PASS SCB shared factor, head slices and logical RoPE position
PASS GDN window unroll and rank-one readout, including zero decay
PASS compensator residual codec reconstruction bounds
PASS partial speculative keep across a quantization boundary
PASS Sage payload byte arithmetic
10/10 CPU-only reference checks passed; no HIP/engine/model tests executed.
```
可直接抽取以下代码保存为 `PolyStrataHerd_design_oracle.py`，或使用附带的独立文件。附录 A–F 的生成脚本也单独提供，便于替换真实 hardware ledger、参数并重新生成矩阵。
```python
"""Small CPU-only mathematical oracle for the proposed Herd attention stack.
Not an implementation of the papers or the upstream engine. No GPU/model needed.
Run: python3 PolyStrataHerd_design_oracle.py (requires numpy).
"""
import math
import numpy as np

RNG = np.random.default_rng(20261129)


def wht(x, block=16):
    x = np.array(x, dtype=np.float64, copy=True)
    if block < 1 or block & (block - 1) or x.shape[-1] % block:
        raise ValueError('WHT block must be a power of two dividing the last axis')
    y = x.reshape(-1, block)
    step = 1
    while step < block:
        z = y.reshape(-1, block // (2 * step), 2, step)
        a, b = z[:, :, 0, :].copy(), z[:, :, 1, :].copy()
        z[:, :, 0, :] = a + b
        z[:, :, 1, :] = a - b
        step *= 2
    return x / math.sqrt(block)


def encode_s4(x, group=256, scale_dtype=np.float16):
    x = np.asarray(x, np.float64)
    d = x.shape[-1]
    if d % group or d % 2 or not np.all(np.isfinite(x)):
        raise ValueError('invalid row')
    a = x.reshape(*x.shape[:-1], d // group, group)
    scale = np.max(np.abs(a), axis=-1) / 7.
    scale = np.where(scale == 0., 1., scale)
    with np.errstate(over='ignore', under='ignore'):
        stored = scale.astype(scale_dtype)
    if np.any(~np.isfinite(stored)):
        raise ValueError('scale overflow; choose an explicit wider format')
    smallest = np.nextafter(scale_dtype(0), scale_dtype(1), dtype=scale_dtype)
    stored = np.where(stored == 0, smallest, stored).astype(scale_dtype)
    codes = np.rint(a / stored[..., None].astype(np.float64)).clip(-7, 7).astype(np.int8).reshape(x.shape)
    u = codes.astype(np.uint8) & 15
    packed = u[..., ::2] | (u[..., 1::2] << 4)
    return packed, stored


def decode_s4(packed, scale, group=256):
    packed = np.asarray(packed, np.uint8)
    scale = np.asarray(scale)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError('invalid scale')
    u = np.empty((*packed.shape[:-1], 2 * packed.shape[-1]), dtype=np.int8)
    u[..., ::2], u[..., 1::2] = packed & 15, packed >> 4
    u[u >= 8] -= 16
    if np.any(u == -8):
        raise ValueError('reserved -8 code')
    d = u.shape[-1]
    return (u.reshape(*u.shape[:-1], d // group, group).astype(np.float64) * scale[..., None]).reshape(u.shape)


def part(scores, values):
    scores, values = np.asarray(scores, np.float64), np.asarray(values, np.float64)
    good = np.isfinite(scores)
    if not np.any(good):
        return (-np.inf, 0., np.zeros(values.shape[-1]))
    m = np.max(scores[good]); weights = np.exp(scores[good] - m)
    return (m, float(weights.sum()), weights @ values[good])


def merge(a, b):
    ma, la, ua = a; mb, lb, ub = b
    if la == 0: return b
    if lb == 0: return a
    m = max(ma, mb); ca, cb = math.exp(ma-m), math.exp(mb-m)
    return (m, ca*la+cb*lb, ca*ua+cb*ub)


def output(p):
    if not p[1] > 0: raise ValueError('no visible key')
    return p[2] / p[1]


def causal_plan(scores, visible, budget, mandatory):
    ids = set(range(visible)); mandatory = set(mandatory) & ids
    if budget < 0 or visible < 1 or len(scores) < visible:
        raise ValueError('invalid plan')
    if not np.all(np.isfinite(scores[:visible])): raise ValueError('non-finite score')
    budget = min(visible, max(budget, len(mandatory)))
    rest = sorted(ids - mandatory, key=lambda i: (-scores[i], i))
    return sorted(mandatory | set(rest[:budget-len(mandatory)]))


def rope_pairs(x, positions, rot=64, base=1e7):
    """Simplified interleaved text-only RoPE for a domain test; NOT Sage's exact layout."""
    y = np.array(x, dtype=np.float64, copy=True)
    theta = np.asarray(positions)[:, None] * base ** (-np.arange(0, rot, 2)/rot)
    a = y[:, :rot:2].copy(); b = y[:, 1:rot:2].copy()
    y[:, :rot:2] = a*np.cos(theta)-b*np.sin(theta)
    y[:, 1:rot:2] = a*np.sin(theta)+b*np.cos(theta)
    return y


def factor(x, rank):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return u[:, :rank], s[:rank, None] * vt[:rank], s


def rec_step(s, alpha, beta, k, v, q):
    minus = alpha*s
    u = beta*(v-minus.T @ k)
    nxt = minus + np.outer(k, u)
    return nxt, u, nxt.T @ q


def materialize(base, updates):
    s = base.copy()
    for a,k,u in updates: s = a*s + np.outer(k,u)
    return s


def readout(base, updates, x):
    # Does not form the full updated matrix, and avoids suffix-prefix division.
    out = np.zeros(base.shape[1]); decay = 1.
    for a,k,u in reversed(updates):
        out += decay * u * np.dot(k, x)
        decay *= a
    return out + decay*(base.T @ x)


def window_step(base, journal, alpha, beta, k, v, q):
    u = beta*(v-readout(base,journal,alpha*k))
    updated = journal + [(alpha,k.copy(),u)]
    return updated, readout(base,updated,q)


def boundary(s, c):
    a,b,_ = factor(s,c)
    residual = s-a@b
    # Illustrative row smoothing, not paper's exact residual quantizer.
    smooth = np.maximum(np.linalg.norm(residual,axis=1), 1e-12)
    r = residual/smooth[:,None]
    scale = max(float(np.max(np.abs(r)))/127, 1e-12)
    q = np.rint(r/scale).clip(-127,127).astype(np.int8)
    return (q,scale,smooth,a,b)


def restore_boundary(b):
    q,s,c,a,v = b
    return c[:,None]*(q.astype(np.float64)*s)+a@v


def run():
    results = []
    def test(name, fn):
        fn(); results.append(name); print('PASS', name)
    def t1():
        x = RNG.normal(size=(11,256)); y = RNG.normal(size=(11,256))
        for h in (16,32,64,128,256):
            np.testing.assert_allclose(wht(wht(x,h),h),x,atol=1e-12,rtol=1e-12)
            np.testing.assert_allclose((wht(x,h)*wht(y,h)).sum(1),(x*y).sum(1),atol=1e-11)
    test('orthogonal WHT and QK invariance', t1)
    def t2():
        for group in (32,64,256):
            x = wht(RNG.normal(size=(4,2,256)))
            x[0,0]=0; x[0,1]*=1e-9
            p,s=encode_s4(x,group)
            y=decode_s4(p,s,group)
            assert p.shape==(4,2,128) and s.shape==(4,2,256//group)
            assert np.all(y[0,0]==0) and np.all(np.isfinite(y))
            expected = np.rint(x.reshape(4,2,256//group,group)/s[...,None]).clip(-7,7)*s[...,None]
            np.testing.assert_array_equal(y,expected.reshape(x.shape))
        p,s=encode_s4(np.array([[ -7.,7.,-1.,0.]]),4,np.float32)
        assert p.tolist()==[[0x79,0x0f]]
        try: decode_s4(np.array([[8]],np.uint8),np.array([[1.]]),2)
        except ValueError: pass
        else: raise AssertionError('reserved code accepted')
        try: encode_s4(np.full((1,256),1e30))
        except ValueError: pass
        else: raise AssertionError('overflow accepted')
    test('S4 codes, scale, zero, tiny and overflow', t2)
    def t3():
        k=RNG.normal(size=(129,256)); v=RNG.normal(size=(129,256)); q=RNG.normal(size=256)
        scores=k@q/16
        native=output(part(scores,v)); rot=output(part(wht(k)@wht(q)/16,wht(v)))
        np.testing.assert_allclose(wht(rot),native,atol=1e-12)
        p,s=encode_s4(wht(k)); kp=decode_s4(p,s)
        np.testing.assert_allclose(kp@wht(q),wht(kp)@q,atol=1e-11)
    test('rotated-domain attention and V inverse',t3)
    def t4():
        for n in (1,2,31,32,33,127,128,129,4095,4096,4097):
            s=RNG.normal(size=n)*60; v=RNG.normal(size=(n,8)); s[1::3]=-np.inf
            p=part(s,v); merged=part(np.empty(0),np.empty((0,8)))
            for i in range(0,n,31): merged=merge(merged,part(s[i:i+31],v[i:i+31]))
            np.testing.assert_allclose(output(p),output(merged),atol=1e-12,rtol=1e-12)
        try: output(part([-np.inf],np.zeros((1,8))))
        except ValueError: pass
        else: raise AssertionError('empty support accepted')
    test('stable split softmax, empty split and boundaries',t4)
    def t5():
        scores=[1.,7.,7.,999.]
        assert causal_plan(scores,3,2,[0])==[0,1]
        assert causal_plan(scores,3,1,[0,2,3])==[0,2]
        assert causal_plan(scores,3,5,[])==[0,1,2]
        q=RNG.normal(size=(7,8));k=RNG.normal(size=(7,8));v=RNG.normal(size=(7,8))
        for i in range(7):
            ids=causal_plan(np.ones(7),i+1,20,[])
            np.testing.assert_allclose(output(part(k[ids]@q[i],v[ids])),output(part(k[:i+1]@q[i],v[:i+1])))
    test('causal support, mandatory union, ties, full support',t5)
    def t6():
        x=RNG.normal(size=(41,3))@RNG.normal(size=(3,32))
        a,b,s=factor(x,3); ids=[9,0,17,2]
        np.testing.assert_allclose(a[ids]@b,x[ids],atol=1e-11)
        for head in range(4): np.testing.assert_allclose(a[ids]@b[:,head*8:(head+1)*8],x[ids,head*8:(head+1)*8],atol=1e-11)
        p=[1024,9,4096,5]; z=RNG.normal(size=(4,256))
        np.testing.assert_allclose(rope_pairs(rope_pairs(z,p),[-i for i in p]),z,atol=1e-12)
        assert set([1,3,5,7]) & set([0,3,4,7]) == {3,7}
    test('SCB shared factor, head slices and logical RoPE position',t6)
    def t7():
        for w in (1,2,8,16,17,32,64):
            s0=RNG.normal(size=(12,10));s=s0.copy();journal=[]
            for i in range(w):
                alpha=(0.,1.,1e-12,0.97)[i%4]; beta=(0.,1.,0.6)[i%3]
                k=RNG.normal(size=12);k/=np.linalg.norm(k);v=RNG.normal(size=10);q=RNG.normal(size=12)
                s,u,o=rec_step(s,alpha,beta,k,v,q)
                journal,ow=window_step(s0,journal,alpha,beta,k,v,q)
                np.testing.assert_allclose(ow,o,atol=1e-11,rtol=1e-11)
                np.testing.assert_allclose(materialize(s0,journal),s,atol=1e-11,rtol=1e-11)
    test('GDN window unroll and rank-one readout, including zero decay',t7)
    def t8():
        s=RNG.normal(size=(16,16));s+=np.outer(RNG.normal(size=16),RNG.normal(size=16))*50
        for c in (0,1,2,4):
            b=boundary(s,c); r=restore_boundary(b)
            assert r.shape==s.shape and np.all(np.isfinite(r))
            scale=b[1]; sm=b[2];err=np.abs(r-s)
            assert np.max(err/(sm[:,None]*scale+1e-30))<0.501
        assert np.allclose(restore_boundary(boundary(np.zeros((16,16)),2)),0.)
    test('compensator residual codec reconstruction bounds',t8)
    def t9():
        # Transactional immutable representation: keep a prefix of pending versions,
        # including a boundary inside a rejected suffix. Tests the contract, not engine hooks.
        W=8; s=RNG.normal(size=(8,8)); base=restore_boundary(boundary(s,1)); j=[]
        inputs=[]
        for i in range(15):
            k=RNG.normal(size=8);k/=np.linalg.norm(k)
            inputs.append((0.93,0.6,k,RNG.normal(size=8),RNG.normal(size=8)))
        def advance(state, data):
            base,j,epoch=state
            j,o=window_step(base,j,*data)
            if len(j)==W: base,j,epoch=restore_boundary(boundary(materialize(base,j),1)),[],epoch+1
            return (base,j,epoch),o
        def run_steps(state, seq):
            versions=[state]; outputs=[]
            for data in seq:
                state,o=advance(state,data); versions.append(state); outputs.append(o)
            return versions,outputs
        initial=(base,j,0); prefix,_=run_steps(initial,inputs[:6]); committed=prefix[-1]
        pending,_=run_steps(committed,inputs[6:12])
        for kept in range(7):
            got=pending[kept]; expected=run_steps(initial,inputs[:6+kept])[0][-1]
            assert got[2]==expected[2] and len(got[1])==len(expected[1])
            np.testing.assert_array_equal(got[0],expected[0]); np.testing.assert_array_equal(materialize(got[0],got[1]),materialize(expected[0],expected[1]))
    test('partial speculative keep across a quantization boundary',t9)
    def t10():
        assert 10*2*2*256*2*262144 == 5*2**30
        assert 10*1088*262144 == 2720*2**20
        assert 10*520*262144 == 1300*2**20
        assert 30*32*128*128*4 == 60*2**20
    test('Sage payload byte arithmetic',t10)
    print(f'{len(results)}/{len(results)} CPU-only reference checks passed; no HIP/engine/model tests executed.')

if __name__=='__main__': run()
```
### G.2 来源与阅读顺序
**固定仓库来源（本次连接 GitHub 读取的代码和文档，不是本机运行）：**
根提交：https://github.com/PamelaSprin47685ghall/PolyStrataHerd/tree/f9a45be7bacf96af4e161d9459d9ada2050be205
- [AGENTS.md](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/AGENTS.md) — 工程红线、硬件、模型、历史性能；具体 config 以实际文件优先
- [.agent/skills/feature-modules/SKILL.md](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/.agent/skills/feature-modules/SKILL.md) — 模块分层/安装 contract
- [.agent/skills/turboquant-overhaul/SKILL.md](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/.agent/skills/turboquant-overhaul/SKILL.md) — 历史 Turbo 优化、负结果及验收
- [README.md](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/README.md) — overlay 概览与 baseline；部分描述较旧
- [configs/strata-sage-a1p5.json](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/configs/strata-sage-a1p5.json) — 当前 524288 配置
- [scripts/serve-sage-a1p5.sh](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/scripts/serve-sage-a1p5.sh) — 实际默认 Turbo4K3V、YaRN factor2、可选其他模块
- [features/CMakeLists.txt](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/CMakeLists.txt) — 当前模块拓扑
- [cmake/HerdFeatureModule.cmake](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/cmake/HerdFeatureModule.cmake) — build-time 依赖闭合与 feature attachment
- [features/core/include/herd/module.hpp](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/core/include/herd/module.hpp) — runtime selection 与 descriptor ABI
- [features/core/include/herd/patch.hpp](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/core/include/herd/patch.hpp) — seam/registry contract
- [features/turboquant-kv/src/seams.cpp](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/turboquant-kv/src/seams.cpp) — 现有11入口、固定行layout与save/load
- [features/turboquant-kv/README.md](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/turboquant-kv/README.md) — 行宽/调用路径与历史诊断
- [features/turboquant-kv/D12-STATUS.md](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/turboquant-kv/D12-STATUS.md) — 65K fused 与并发回滚/未测项
- [features/turboquant-kv/MEASUREMENTS.md](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/turboquant-kv/MEASUREMENTS.md) — 应在开发P0核对完整记录
- [features/dflash2/SEAM-CONTRACT.md](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/dflash2/SEAM-CONTRACT.md) — 可替换符号与native lookup/窗口边界
- [features/stable-checkpoint/README.md](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/stable-checkpoint/README.md) — host buffer lifetime 与 munmap 回归
- [features/resident-trim/README.md](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/resident-trim/README.md) — expert host页保留 guard
- [features/yarn-rope/include/yarn_config.hpp](https://github.com/PamelaSprin47685ghall/PolyStrataHerd/blob/f9a45be7bacf96af4e161d9459d9ada2050be205/features/yarn-rope/include/yarn_config.hpp) — RoPE scaling参数

上游固定提交：https://github.com/simplexai-labs/PolyStrata/tree/d62dfacbe185dfbb447e79c5fb1091ae189afc64 。关键源码：
- [qwen35.cpp](https://github.com/simplexai-labs/PolyStrata/blob/d62dfacbe185dfbb447e79c5fb1091ae189afc64/engine/src/poly/qwen35.cpp) — load_geometry、alloc_caches、save_layer、GDN、attn_store、save/load rows
- [qwen35.hpp](https://github.com/simplexai-labs/PolyStrata/blob/d62dfacbe185dfbb447e79c5fb1091ae189afc64/engine/src/poly/qwen35.hpp) — Block、domain、scratch、attention/gdn函数
- [engine.hpp](https://github.com/simplexai-labs/PolyStrata/blob/d62dfacbe185dfbb447e79c5fb1091ae189afc64/engine/src/poly/engine.hpp) — native state/row bytes、seq_buf/seq_state、bind/copy/keep、snapshot layout
- [conversations.hpp](https://github.com/simplexai-labs/PolyStrata/blob/d62dfacbe185dfbb447e79c5fb1091ae189afc64/engine/src/poly/conversations.hpp) — native Saved format、marks、恢复校验

**论文及参考实现（方法来源，原平台结果不外推；本文未完整复现作者代码）：**
- HachiWare: One-Shot Selective SVD in a Dual-Branch Framework for KV Cache Compression, Shao et al., EMNLP 2026. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1520/)，[论文](https://aclanthology.org/2026.emnlp-main.1520.pdf)。重点 §3、Appendix A.2–A.4（pre-RoPE K、K/V分别factor、SCB与EB、同层anchors、aux memory）；本设计的lagged refresh、anchor Q8、segmented、SAW EB 是需单独验证的适配。
- BFLA: Block-Filtered Long-Context Attention Mechanism, Wu et al., [arXiv:2605.12193v2](https://arxiv.org/abs/2605.12193v2)，[作者仓库](https://github.com/Alicewithrabbit/BFLA)。V2 compact post-RoPE index、Ratio-K、query-tile sharing、protected tail；本轮 arXiv v2 HTML 直读失败，版本和机制通过论文索引/公开文本核对，未取得完整官方默认参数与代码快照。
- LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization, Pan et al., [arXiv:2609.38166v3](https://arxiv.org/html/2609.38166v3)，[作者仓库](https://github.com/leapquant/LeapQuant)。§3 Eq.1–7、Appendix A/B；窗口、compensators、smoothing 的实现参数需进一步固定，本文 oracle 不是官方 residual codec。
- SAW-INT4: System-Aware 4-Bit KV-Cache Quantization for Real-World LLM Serving, Jia et al., [arXiv:2604.19157](https://arxiv.org/abs/2604.19157)，[作者仓库](https://github.com/togethercomputer/saw-int4)，[rotation mode说明](https://github.com/togethercomputer/saw-int4/blob/main/docs/bdr_env_vars.md)。本地 Herd-SAW-S4 格式、FP16 scale、候选 group size 是显式设计选择，不保证官方二进制兼容。
- 模型文件：[SAGE-A1P5-DERISKED-GSQ-RCO-GGUF](https://huggingface.co/Heitor0408/SAGE-A1P5-DERISKED-GSQ-RCO-GGUF)。本轮模型卡直读失败，具体文件大小、张量和几何依仓库记录；开发时必须校验实际 GGUF 与 tokenizer。

### G.3 附录规模与解释
预算与登记册数量（均由生成器的实际循环行数统计）：
| 附录 | 数据行数 | 状态 |
| --- | --- | --- |
| A | 240 | 计算值 |
| A2 | 72 | 计算值 |
| B | 240 | 计算值 |
| C | 840 | 计算值 |
| D | 324 | 计算值 |
| D2 | 48 | 计算值 |
| E | 432 | 计算值 |
| E2 | 60 | 计算值 |
| F1 | 72 | 待执行用例 |
| F2 | 64 | 待执行用例 |
| F3 | 144 | 待执行用例 |
| F4 | 45 | 待执行用例 |
| F5 | 96 | 待执行用例 |
| F6 | 260 | 待执行用例 |
| F7 | 144 | 待执行用例 |
| F8 | 35 | 待执行用例 |

正文与附录合并文件是设计交付。其超过 400 KB 的体积来自原创说明、公式、带不同参数的可计算账本与待执行验收登记册；没有附入论文全文、仓库源码副本或无意义 padding。GPU 真机和仓库实现尚未发生。
