# DFlash2 production integration (PolyStrataHerd)

Owns one decision: how a DFlash2 draft model reaches the **shipped**
`strata-poly` decode loop without editing `third_party/upstream`.

## What upstream already has (verified by inspection, 2026-11-26)

| Fact | Where | Consequence |
|---|---|---|
| Upstream DFlash2 drafter, hard-wired to one model shape | `engine/include/strata/core/dflash2.hpp`, `engine/src/core/dflash2.cpp`, `engine/src/kernels/cuda/dflash2.cu`; `load()` ends with `N_ != 2560 \|\| L_ > 8 \|\| window_ + 16 > kRing` → `"not the Flash-Next drafter this engine was written for"` | It is written for `incoai/Qwen3.8-Flash-Next-DFlash2` (hidden 2560, 5 layers, inter 7680, 5 taps). The selected Qwen3.6 drafter is hidden 2048, 6 layers, inter 6144, 8 taps, so `load()` refuses it and no repack can change that. `features/dflash2/forward/*` therefore does **not** duplicate this code: it is the only implementation that can run the selected checkpoint. |
| Compiled for CUDA **and** HIP builds | `cmake/strata_gpu_engine.cmake:12,97,313` — "exists in the CUDA and HIP builds; the Metal and SYCL builds compile without it" | True of the upstream implementation, and only relevant if that implementation is ever used — which it cannot be for this checkpoint. The gfx1030 build already has the local HIP kernels (`forward/*.hip`), so no kernel port is needed either way; the statement is recorded to stop a future reader from re-deriving the CMake condition, not as an argument for linking upstream code. |
| Drafter weight format: GGUF, read directly | `features/dflash2/loader/src/loader.cpp` (asserts `general.architecture == "dflash"` plus 14 geometry keys, `rope.freq_base`, eps, `causal=false`, the eight `target_layers`, all six sliding-window flags; accepts tensor types 12/14/0 only) | The selected drafter needs **no packing step**: it is already a GGUF the local loader reads. The upstream `q4_`/Q8_0-vs-Q4_0 pack path belongs to the Flash-Next drafter and is irrelevant here. Do not confuse the two: **Q4_0 is not Q4_K_M**, and the selected file is real Q4_K_M (`Q4_K ×54`, `Q6_K ×4`, `F32 ×38`, `file_type=15`), so the user's Q4_K_M requirement is met by the asset itself rather than by a Q4_0 approximation. |
| Reference round API (upstream shape) | `draft(taps_dev, n_new, pos0, anchor, drafts, probs, err)`, `draft_launch`/`draft_finish`, `context`/`context_async`/`context_wait`, `prepare`, `set_max_drafts`, `begin_request`, `note_rows` | This is upstream's vocabulary, not a callable interface for us: the selected checkpoint cannot enter `Dflash2Drafter` at all. Read it as the protocol a round needs — request start, prepare, per-round context for committed rows, draft, verify — and check what `features/dflash2/driver` already names before inventing different names. |
| Taps requirement (upstream shape) | `draft()` takes `float taps_dev [n][5 * n_embd]` from 5 tap layers; buffer must be the same device pointer every call (graphs captured on it) | That is the Flash-Next contract (5 taps, hidden 2560). The selected Qwen3.6 drafter takes **8** taps of hidden 2048, projected by `fc.weight[16384, 2048]`, so the local forward stack owns its own persistent per-slot taps buffer; the upstream buffer rule carries over in spirit only (allocate once per slot, reuse every round), not as a call signature. |
| Only consumer today | `engine/src/program/generate.cpp` (`--draft dflash2`, `STRATA_BATCH_DF2`, `STRATA_DF2_*`) | That is the **strata**, not the **poly** generation loop. |
| Poly has no drafter | `engine/src/poly/qwen35.cpp` has zero `Dflash2`/`dflash`/`drafter` matches; grep over `engine/src/poly` for `Dflash2Drafter` finds nothing | This is the entire integration gap. `strata-poly` cannot select DFlash2 today. |

The drafter checkpoint is **already chosen and on disk**:
`/home/kunweiz/models/dflash2-qwen36-35b-a3b/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf`
(314,976,448 B, `sha256=cd3c4e70…7541`, matching the HF cache's LFS hash, so the download is
complete; the same repo also holds BF16 and IQ3_M). Its metadata is `general.architecture =
dflash`, hidden 2048, 6 layers, inter 6144, heads 32/kv 8/head_dim 128, `sliding_window=2048`
on all six layers, `target_layers=[2,7,12,17,23,28,33,38]`, vocab 248320, fused from
`Qwen/Qwen3.6-35B-A3B`.

Compatibility with SAGE-A1P5 is established **statically**, by field comparison only: hidden
2048 equals the target's `embedding_length`; the eight tap layers are present in a 40-layer
stack; vocab 248320 and `bos 248044 / eos 248046` match; tokenizer pre is `qwen35` on both
sides. The real checkpoint has also passed local loader, weight assembly and CPU forward
smoke checks. Those checks do **not** establish numerical parity with an independent
implementation, GPU parity, or draft quality. Three separate questions must stay separate:

1. **Shape/vocabulary compatibility** — static, checked from the GGUF headers (above).
2. **Loader acceptance** — checked at run time against the real file, including tensor
   payload bounds/overlap validation, and followed by weight assembly and a CPU forward smoke.
   This is an execution check, not an independent numerical reference.
3. **Draft quality** — acceptance rate, KL against the no-draft baseline and speed: entirely
   unmeasured. This is the real remaining risk, and no amount of header comparison reduces it.

## Decision

Implement the drafter inside `features/dflash2/forward/*` and drive it from a poly seam.
Those files are **not** a duplicate of upstream, they are the only implementation that can
run this checkpoint: upstream `Dflash2Drafter` refuses it at `load()` (`N_ != 2560`). Keep the
whole local stack, in its present roles:

- `loader/` — reads the GGUF above directly; no packing step and no intermediate format.
- `forward/{attention,conv,elementwise,model,projection}` — the HIP forward for 6 layers,
  8 taps, hidden 2048 (`fc.weight[16384, 2048]`).
- `selector/`, `sampling/`, `state/` — selector codebooks (`rank 256`, `top_k 16`) and row
  bookkeeping for the speculative round.
- `taps/` — `engine_capture.cpp` already validates the target as `n_embd 2048`, `n_layer 40`,
  `lo 0`, i.e. it assumes this exact target; `taps.hip` collects the activations.
- `driver/` — `engine_window.hpp` verifies a window against the live poly engine; the window
  driver owns round bookkeeping.

Upstream host code is still worth reading for the round protocol (`begin_request`,
`prepare`, `context`/`note_rows`, `set_max_drafts`, verify-and-`keep`), but its pack format,
tap width and admission checks do not transfer.

## Seam shape (next delivery)

`features/<name>/` with `herd_declare_feature(... HOOK_UPSTREAM_TUS src/poly/qwen35.cpp
src/poly/engine.cpp)`:

1. Hook the poly decode step that produces token logits (same TU pair as
   `features/turboquant-kv`), plus a read-only tap capture on **eight** layers —
   `{2,7,12,17,23,28,33,38}` — of hidden width 2048, matching the checkpoint's
   `target_layers` and `fc.weight[16384, 2048]`.
2. On the first request of a slot: allocate one persistent taps buffer, then the local
   round start (`begin_request`-equivalent), `prepare(taps_dev)`, `set_max_drafts`.
3. Per round: `context`/`note_rows` for committed rows, then the local drafter's `draft()`;
   hand the drafts to the existing `Engine::window(...)` verify and `keep(matched)`.
4. Switch off ⇒ bit-identical to the zero-patch baseline (mandatory gate).
5. The existing `--draft-model FILE` is an MTP input, not a DFlash2 route. A
   future integration must identify a DFlash GGUF before native MTP loading,
   preserve existing MTP behavior, and reject unsupported combinations by name;
   the exact user-facing routing remains to be designed. `dflash2_pack.py` is
   not part of the selected checkpoint's flow.

## Gates before claiming production

- Off-switch: `HERD_FEATURES=none` binary is bit-identical to the official build.
- On-switch numeric: KL + top1 against the no-draft baseline, acceptance rate recorded
  (never assumed), and every accepted row re-verified against the target's own logits.
- Speed: AGENTS §4 protocol — 512 tokens, all 511 intervals, single stream and 2-way
  concurrency, cold start included.

## Open verification

**Static facts, established by reading files or headers (not by running anything):**

- The asset exists and is complete: `Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf`, 314,976,448 B,
  `sha256=cd3c4e70…7541`, equal to the hash recorded in its HF cache metadata.
- Its header is the one `loader.cpp` demands: `dflash` architecture, 6 blocks, hidden 2048,
  inter 6144, 32/8 heads, head_dim 128, `block_size 8`, `conv_kernel_size 2`,
  `conv_group_size 16`, `selector_rank 256`/`top_k 16`, `sliding_window 2048`,
  `context_length 262144`, `rope.freq_base 1e7`, `causal=false`,
  `target_layers [2,7,12,17,23,28,33,38]`, 96 tensors in a Q4_K/Q6_K/F32 mix.
- `features/dflash2/CMakeLists.txt` declares 15 plain `add_library(... STATIC ...)` targets
  and **no** `herd_declare_feature` / `HOOK_UPSTREAM_TUS`, so the module is outside the herd
  switchboard and is not attached to `strata-poly`. This is the wiring gap, and it is code
  work, not a research question.
- Upstream drafter symbols are absent from the shipped product:
  `nm -C build/upstream/strata-poly | grep -ci dflash2` = 0 and
  `nm -C --defined-only build/upstream/libstrata_core.a` = 0, because
  `engine/cmake/strata_gpu_engine.cmake:313` puts `src/core/dflash2.cpp` in `strata_engine`,
  which poly does not link. That fact *blocks the upstream-drafter route* and says nothing
  against the local forward stack, which brings its own sources and needs no upstream symbol.

**Runtime checks still open:**

- Compare the real-weight CPU forward against an independent known-good reference, and
  compare GPU output to that reference. The CPU smoke ran a deterministic forward twice
  using real Q4_K/Q6_K weights and checked finite, identical results; it does not prove parity.
- Tap capture on layers `{2,7,12,17,23,28,33,38}` of the poly engine — are the eight
  activations the drafter expects, in the order `fc` was fused with?
- Acceptance rate, KL and top1 against the no-draft baseline; then AGENTS §4 speed
  (512 tokens, all 511 intervals, single stream and 2-way concurrency, cold start included).

Nothing above is a claim that the feature works. The user's request was to land Q4_K_M
DFlash2 drafting; the checkpoint and local implementation exist, but switchboard wiring,
poly decode integration and production runtime validation remain unfinished.

## Integration constraints established by source inspection

The poly decode loop in `engine/src/poly/main.cpp` owns the speculative round:
`guesses.begin` → `engine.draft` → `engine.window` → target sampling →
`engine.keep` → policy update. Each accepted guess must be verified against the
actual target sampling history.

**Do not enable this path by setting `Engine::draft_`.** Although inline
`drafts()` reads that flag, `Engine::eval()` also uses it to select MTP output
buffers, and `Engine::keep()` invokes `draft_rows()` when it is set. These are
contracts of the native MTP block, not an independent DFlash2 switch. The target
has no such block and its buffers cannot be assumed present.

The upstream `--draft-model` option is also an MTP path: `Engine::load()`
passes it to `Shards`, and `load_shape()` rejects a checkpoint without
`blk.40.nextn.eh_proj.weight`. Calling the original `load()` unchanged with the
DFlash checkpoint therefore fails before any post-load hook. Any eventual
routing must distinguish formats before that call and preserve the MTP behavior.

The local proposal contract is `first_position == engine.pos()`, the anchor's
position. `block_rows` includes the anchor (2–8); the returned count is
`block_rows - 1`. Prefix taps end just before `first_position`. The diagnostic
`features/dflash2/taps/tests/integrated_test.cpp` demonstrates this convention.

`capture_eval_rows` and `capture_window_rows` wrap explicit engine calls; merely
installing their layer-tail hook does not capture ordinary prefill or decoding.
Production integration must connect normal prefill, single-token evaluation,
window verification and partial `keep`, and handle request resets, cached
prefix restoration, slot ownership, and graph replay. The current capture
adapter explicitly rejects graphs, split engines and halved windows. A valid
implementation must either support these modes or reject them before mutating
engine state; it must not silently lose taps.

The batched native-MTP path has another hard dependency beyond the gate:
`Engine::step()` writes guessed rows through `seq_state(seq, hn_)` even when
`draft_` is false (`engine.cpp:7675-7680`), while Sage has null `hn_`.
`seq_state` subtracts `state_` from that null pointer, so replacing only
`steps_guesses()` and `draft_many()` is undefined behavior. `--batch-mtp`
allocates `step_snap_` for recurrent state independently of `draft_`, but
does not allocate `hn_`; a safe adapter must resolve that write as well as
slot-specific taps and lifecycle before arming batch speculation.

The inline `guesses_at_once()` and `drafts()` also govern the scheduler in
`Session::generate()`. A block-at-once drafter masquerading as a token-at-a-time
MTP drafter skews the policy's cost accounting. An integration design must
address both the scheduler contract and `draft_`'s native state dependencies,
not just install a `draft()` seam.

The local forward and selector remain diagnostic, synchronous, and not yet
validated against an independent reference or the live target. No production
DFlash2 behavior is claimed.

## 实测状态（2026-11-27 第七轮，编译 + 正确性 + 512-token A/B）

- 二进制 `build-dflash2/upstream/strata-poly` md5 **`97a7899f7ce77b633801b29fd0da24e9`**；`ninja -C build-dflash2 strata-poly -j4` 同步 6m24s 建成。`HERD_MODULES=dflash2` + `HERD_SEAM_TRACE=1` → 7 seam live。
- 全部实测数字与命令见 `features/dflash2/VERIFICATION.md` 第七轮。要点：
  - **32-token 冷启动**：`none` 75.0 tok/s vs `dflash2` 55.6–56.0 tok/s（0.75×）。draft 16.2 ms/轮（forward 8.2 + selector 7.9）+ window 23.5 ms，14 轮 × 2.29 token。
  - **512-token（`tools/bench_modules.py`，3 轮交错，`/tmp/dfp/bench3.json`）**：round 0 **0.543×**（首轮冷态，`p95 56.82 ms`）、round 1 **1.106×**、round 2 **1.060×**。稳态两轮 p50 12.97 / 13.04 ms vs `none` 13.77 / 14.13 ms ⇒ **长驻服务的生产口径下已反超 6–11%**；首轮输是进程刚加载的冷态，不是每轮成本。三轮均值 0.90× 全由首轮拖累。`first8` 六组全同。
  - prefill 确定为 **0.64×**（45 vs 69 tok/s）：armed 时 tap 采集挂在 prefill 的 `eval` 上，是尚未处理的确定损耗。
  - **正确性锚点**：`--window 1`（不草稿）32 token 与 `none` 逐位相同；armed 两次运行彼此逐位相同 ⇒ 集成不改变 target 输出，armed 与 none 的分叉只来自上游多行 window 与单行 eval 的浮点差。
- **否决性数学（决定后续一切）**：window 边际 5.8 ms/行，每行只买 0.34 token ⇒ 草稿路径边际 17.1 ms/token > 裸跑 13.34。**接受率必须 > 43.5% 才可能盈利**，实测 0.31–0.51。draft 快慢救不了：`HERD_DFLASH2_MAX_ROWS=1/3/7` 三档的 draft 成本完全相同（Q4_K GEMV 的 ALU 主导，27 GB/s = 5% 带宽），窗口加宽只增成本。
- `--window` 生效到 `most`（`--window 1` → `rounds=0`），但 seam 的 `g_max_rows` 与上游 `kBlockWindow=4` 把 `offered` 封顶 4；`--window 8` 与 `--prompt-batch 1024` 均不改变 `proposed`（=窗口 guess 数，恒 1–4）。
- **叠加 `turboquant-kv`：已实测可行**（`/tmp/dfp/stack.json`，`build-turbo` md5 `4cf8c5f1`，128 token，四组 `first8` 全同）：`none` 69.04 / `tq` 64.19 (0.930×) / `dflash` 76.88 (**1.114×**) / `both` 76.51 (**1.108×**) ⇒ 叠加保持 DFlash2 全部收益，`tq` 的 −7% 被完全盖过。`--batch 0` 不再是障碍。代价在 prefill（0.82×）。新二进制（`97a7899f`，不含 turbo）与 turbo 的组合尚未测。
- **（第九轮更正，2026-11-28）上面 `dflash 1.114×` / `both 1.108×` 作废**：`build-turbo`/`build-dflash2` 的运行中 DFlash2 曾在 `arm_rows` 处被 `disabled: multi-row windows need the expert path on the card`（专家 10194/10240，差 46 槽），整段一个草稿也没做，两组的差别只是 `slots`。修复后的真值（md5 `934f4075`，512 token × 2 轮交错）：round 0 **0.537×**、round 1 **1.039×**、prefill **0.65×**。
- **md5 链**：`c25544c6`（第三轮）→ `87460bf6`（第五轮）→ `7aa30ae5`（第六轮）→ `97a7899f`（第七轮）→ `073c774d`（第八轮 F1/F2/F3）→ `934f4075`（arm retryable 修复）→ **`d55a5ebd`（+ unsynced 计数器）**。`ctest -R dflash2` 在 `073c774d` 与 `934f4075` 上均 **20/20 PASS**；`HERD_SEAM_TRACE=1 HERD_MODULES=dflash2` 均 **7 seam live**。
- ~~**下一任的第一件事**：512 token 只用独立 `--log-dir` 重跑并数 `draft round=`（本轮 512 只留下 10 行，64 token 有 34 行，`unsynced=0`，矛盾未分辨）；在分辨之前不要把 `accept=0.125` 当作草稿质量上限。~~ **已解决（2026-11-28）**：独立 `--log-dir` 下 512 token 有 **169** 条 `draft round=` / `round asked=`，`--batch 0` 无 `unsynced`；旧日志的 10 行是 `rounds=2` 先后写同一个 `dflash.log` 后的尾部残留。真值 accept **0.6867**。第二件事：让 `all_cached()` 在首个请求前成立（`--vram-reserve-mib 512` 或 `--expert-gpu-reserve-mib 0`），这是同时修 prefill 0.65× 与冷启动 0.537× 的唯一杠杆。
- **（已实测，2026-11-28）`--vram-reserve-mib 512 --expert-gpu-reserve-mib 0` 让 `arm skip` 与 `disabled` 全部消失**（96 token，md5 `d55a5ebd`，`/tmp/dfp8/logs5`）：专家 10240/10240、`card_routes()` 恒真、多行 window 的 tap 全程录取；配 `HERD_DFLASH2_WARMUP_ROUNDS=0` 得 decode **51.86 tok/s**、accept **0.6163**（旧配置 41.17 / 0.329，**+26%**）。**这是 dflash2 的生产配置基线**，写进任何 512 A/B 的命令行。prefill 仍 0.65×，与 reserve 无关。

## 最终判决（2026-11-28，512 token 四方 A/B，md5 `1de183ff`）

只有当二进制同时包含两模块时才能测叠加：`build-dflash2/upstream/strata-poly` + `-DHERD_FEATURE_TURBOQUANT_KV=ON` 重建后 18 seam；`d55a5ebd` 只有 dflash2，`b7dcae63` 的 dflash2 是旧版（无 `arm skipped` / `unsynced` 计数器），两者都不能当叠加基准。

none 75.94 / tq 78.01 / dflash 47.32 / both 47.44 tok/s（32-token prompt，`--batch 0 --no-graphs`，512 token，独立日志）。dflash 仍输裸跑 1.6 倍，原因已量化拆开：

- **捕获簿记 15.5 ms/次**：`HERD_DFLASH2_DRAFT=0`（只捕获）得 34.93 tok/s，比 none 的 75.94 慢一倍多。arm/disarm 各一次 `hipStreamSynchronize`，加 8 层 tail 拷贝与 drain。这是此前从未单测过的成本，**比草稿本身更容易被忽视**。
- **草稿 35.4 ms/轮**：64.03 ms/轮 − 13.17 − 15.46。
- 赢的条件是 3.03 tok/轮 × 13.17 = **39.9 ms/轮**；当前 64.0。
- p95 54.95 ms（none 16.72）= 草稿每轮重算整段前缀、无增量 KV。512 token 越跑越慢是结构性的，不是调度毛刺。

下一步的优先级（按可拿到的 ms）：增量 KV 缓存（压 D 与 p95，最大）> 消掉每轮一次 armed 操作（压 B，需把 commit 合并到 window 的 drain 里）> 提高每轮产出（accept 0.687 → 3.03 tok/轮，理论 8）。
